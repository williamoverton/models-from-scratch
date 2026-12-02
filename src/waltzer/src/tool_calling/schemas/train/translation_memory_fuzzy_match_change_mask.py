"""Describe changed source tokens; fuzzy similarity does not authorize reuse."""

from difflib import SequenceMatcher
from functools import partial
from hashlib import sha256
import json
import re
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


TERMS = (
    ("Pack", "pear", "plum", "boxes"),
    ("Print", "draft", "final", "copies"),
    ("Order", "brass", "steel", "clips"),
    ("Rinse", "blue", "green", "trays"),
    ("Use", "red", "blue", "skeins"),
    ("Mix", "yellow", "orange", "batches"),
    ("Reserve", "small", "large", "rooms"),
    ("Label", "east", "west", "bins"),
)
STATES = ("agrees", "differs", "no audit", "no baseline")
TOKEN_RULE = "Case-fold for comparison. Decimal numbers stay whole; tokenize runs of other word characters excluding underscores and digits. Ignore remaining punctuation. Index from zero; ends are exclusive."
TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")


def _fixtures():
    rng = Random(85293)
    records = {}
    states = list(STATES) * 240
    rng.shuffle(states)
    for key, state in zip(rng.sample(range(10000, 99999), len(states)), states):
        verb, former, current, noun = rng.choice(TERMS)
        first, second, audited = rng.sample(range(2, 30), 3)
        if noun in ("skeins", "batches"):
            first, second, audited = (
                f"{number}.{rng.randrange(10)}" for number in (first, second, audited)
            )
        mode = rng.choice(("both", "word", "number", "insert", "remove", "punctuation"))
        old = f"{verb} {first} {former} {noun}"
        new = f"{verb} {first if mode in ('word', 'punctuation') else second} {current if mode in ('both', 'word') else former} {noun}"
        if mode == "remove":
            old += " today"
        elif mode == "insert":
            new += " today"
        elif mode == "punctuation":
            new = new.upper() + "!"
        old += "."
        if state == "no baseline":
            old = None
        # The separately captured audit can disagree on either side of the comparison.
        audit = None
        if state == "agrees":
            audit = (old, new)
        elif state == "differs":
            audit = (
                (old.replace(str(first), str(audited), 1), new)
                if rng.randrange(2)
                else (old, f"{verb} {audited} {former} {noun}")
            )
        records[str(key)] = old, new, audit
    return records


RECORDS = _fixtures()


def _tokens(text):
    return TOKEN.findall(text)


def _fingerprint(old, new):
    tokens = [[token.casefold() for token in _tokens(text)] for text in (old, new)]
    return sha256(
        json.dumps(tokens, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()[:12]


def _source_pair(job):
    old, new, _ = RECORDS[job]
    return {"baseline": old or "not stored", "edited": new}


def _mask(job):
    old, new, _ = RECORDS[job]
    if old is None:
        return {"status": "no baseline"}
    old_tokens, new_tokens = _tokens(old), _tokens(new)
    matcher = SequenceMatcher(
        None,
        [token.casefold() for token in old_tokens],
        [token.casefold() for token in new_tokens],
        autojunk=False,
    )
    intervals = []
    for op, a, b, c, d in matcher.get_opcodes():
        status = {
            "equal": "retained",
            "insert": "inserted",
            "delete": "removed",
            "replace": "changed",
        }[op]
        before, after = " ".join(old_tokens[a:b]), " ".join(new_tokens[c:d])
        tokens = before if before == after else f"{before or '∅'} → {after or '∅'}"
        intervals.append(f"{status} {a}:{b}→{c}:{d} ({tokens})")
    return {"mask": "; ".join(intervals), "pair_fingerprint": _fingerprint(old, new)}


def _audit_snapshot(job):
    _, _, audit = RECORDS[job]
    if audit is None:
        return {"snapshot": "not recorded"}
    old, new = audit
    return {"snapshot": f"{old} → {new}", "pair_fingerprint": _fingerprint(old, new)}


def _verify(job, pair_fingerprint):
    observed = _audit_snapshot(job).get("pair_fingerprint")
    if observed is None:
        return {"status": "no audit"}
    return {
        "audit_fingerprint": observed,
        "status": "agrees" if observed == pair_fingerprint else "differs",
    }


def _policy(job):
    _, new, _ = RECORDS[job]
    return {"rule": TOKEN_RULE, "example": new, "tokens": _tokens(new)}


def _cases(rng, count, *, state=None):
    if state is None:
        pool = list(RECORDS)
    else:
        pool = []
        for job, (old, new, _) in RECORDS.items():
            observed = (
                _verify(job, _fingerprint(old, new))["status"]
                if old is not None
                else "no baseline"
            )
            if observed == state:
                pool.append(job)
    for job in rng.sample(pool, count):
        yield {"job": job}


COMPARE = User(
    (
        "Diff old vs edited source for {job}: report retained, inserted, removed and changed token spans. If a baseline exists, verify the compared pair against audit. No translation reuse.",
        "For {job}, what source tokens stayed or changed? Include additions and deletions. If you can make a mask, check its source pair with the independent snapshot; don't reuse the old target.",
        "Show the source-token change mask for {job}. Check the pair against audit only if both source versions exist. This isn't approval to reuse French text.",
    )
)
FINDINGS = {
    "agrees": "Old→new token spans (0-based, end-exclusive): {mask.mask}. The independent audit confirms the source pair, not target reuse.",
    "differs": "Provisional old→new spans (0-based, end-exclusive): {mask.mask}. The audit contains a different source pair; don't reuse the target.",
    "no audit": "Old→new token spans (0-based, end-exclusive): {mask.mask}. No independent audit was filed; this is unverified and doesn't clear target reuse.",
    "no baseline": "There is no stored baseline. I can't label any token retained, inserted, removed or changed, or support target reuse.",
}


def _compare(state):
    steps = [COMPARE, Call("mask", save_as="mask", job="{job}")]
    if state != "no baseline":
        steps.append(
            Call("verify", job="{job}", pair_fingerprint="{mask.pair_fingerprint}")
        )
    steps.append(Assistant((FINDINGS[state],)))
    return Task(state, (tuple(steps),), partial(_cases, state=state))


def _lookup(tool, prompts, answer, **args):
    return Task(
        tool, ((User(prompts), Call(tool, **args), Assistant((answer,))),), _cases
    )


JOB = Parameter(("job", "comparison_ref"))
SCHEMA = Schema(
    "translation_memory_fuzzy_match_change_mask",
    (
        Tool(
            "mask",
            ("diff_source_tokens", "read_fuzzy_change_mask"),
            (
                "Compare source tokens, returning indexed spans and a pair fingerprint.",
                "Return retained/inserted/removed/changed source ranges; use the configured tokenizer.",
            ),
            (JOB,),
        ),
        Tool(
            "verify",
            ("compare_audit_pair", "verify_mask_inputs"),
            (
                "Compare a mask's source-pair fingerprint with independent audit capture.",
                "Check normalized source tokens against a separate snapshot.",
            ),
            (JOB, Parameter(("pair_fingerprint", "mask_digest"))),
        ),
        Tool(
            "pair",
            ("read_source_pair", "show_source_edit"),
            (
                "Read baseline and edited source without diffing.",
                "Show source versions from the memory job.",
            ),
            (JOB,),
        ),
        Tool(
            "audit",
            ("read_audit_snapshot", "lookup_frozen_sources"),
            (
                "Read independently captured baseline and edited sources.",
                "Show audit's stored source pair without computing a mask.",
            ),
            (JOB,),
        ),
        Tool(
            "policy",
            ("read_diff_tokenizer", "get_token_range_rules"),
            (
                "Show tokenization rules and tokenize the job's edited source.",
                "Read how case, punctuation, decimals and bounds are treated, with this job as an example.",
            ),
            (JOB,),
        ),
    ),
    tuple(_compare(state) for state in STATES)
    + (
        _lookup(
            "pair",
            (
                "Show the old and edited source strings for {job}, without marking edits.",
                "What's the source pair on {job}? Just read the versions.",
                "For {job}, pull the raw source input and edit. Don't apply the old translation.",
            ),
            "Baseline: {result.baseline}\nEdited: {result.edited}",
            job="{job}",
        ),
        _lookup(
            "audit",
            (
                "Read the captured audit source pair for {job}, not the working source.",
                "What did the independent audit store on {job}? No comparison yet.",
                "Give me the frozen audit input for {job}; I don't need the live edit.",
            ),
            "Independent snapshot: {result.snapshot}.",
            job="{job}",
        ),
        _lookup(
            "policy",
            (
                "How would {job}'s edited source tokenize? Include decimal, punctuation and range rules.",
                "Give me the token rules and an example from {job}, not a version diff.",
                "Show what counts as a token in {job}'s edited line and where offsets start.",
            ),
            "{result.rule} Edited-line tokens: {result.tokens}.",
            job="{job}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "mask": (direct_case, _mask),
    "verify": (direct_case, _verify),
    "pair": (direct_case, _source_pair),
    "audit": (direct_case, _audit_snapshot),
    "policy": (direct_case, _policy),
}
