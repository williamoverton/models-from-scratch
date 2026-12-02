"""Assess category eligibility and award exclusivity without editing nominations."""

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


RULES = {
    "Camera Jury": ("documentary", 52, "Discovery"),
    "Story Jury": ("fiction", 38, "Audience"),
    "Frame Jury": ("animation", 24, "Innovation"),
    "Screen Jury": ("fiction", 47, "Encore"),
}
FORMATS = ("documentary", "fiction", "animation")
KINDS = ("clear", "ineligible", "exclusive", "unknown", "hold")
POSTED_STATES = (
    ("eligible", "clear"),
    ("ineligible", "clear"),
    ("eligible", "blocked"),
    ("eligible", "unknown"),
)


def _status(actual_format, minutes, required_format, limit, other):
    eligibility = (
        "eligible"
        if actual_format == required_format and minutes <= limit
        else "ineligible"
    )
    exclusivity = {
        "nominated": "clear",
        "not nominated": "clear",
        "awarded": "blocked",
        "register unavailable": "unknown",
    }[other]
    return eligibility, exclusivity


def _fixtures():
    rng = Random(17509)
    keys = iter(rng.sample(range(0x10000000, 0xFFFFFFFF), 224 * len(KINDS) * 3))
    entries, policies, dockets, receipts, notes = {}, {}, {}, {}, {}
    pools = {kind: [] for kind in (*KINDS, "audit_match", "audit_diff")}
    for _ in range(56):
        for kind in KINDS:
            for posted in rng.sample(POSTED_STATES, len(POSTED_STATES)):
                film, docket, receipt = (f"{next(keys):08x}" for _ in range(3))
                category = rng.choice(tuple(RULES))
                need_format, base_limit, other = RULES[category]
                limit = base_limit + rng.randrange(-5, 6)
                policies[film, category] = (need_format, limit, other)
                actual_format = need_format
                minutes = limit - rng.randrange(0, 12)
                if kind == "ineligible":
                    if rng.choice((True, False)):
                        minutes = limit + rng.randrange(1, 8)
                    else:
                        actual_format = rng.choice(
                            [fmt for fmt in FORMATS if fmt != need_format]
                        )
                other_state = {
                    "exclusive": "awarded",
                    "unknown": "register unavailable",
                }.get(kind)
                if other_state is None:
                    other_state = rng.choice(("nominated", "not nominated"))
                evidence = (actual_format, minutes, other_state, docket)
                entries[film] = (category, other, evidence)
                dockets[docket] = (film, kind == "hold", receipt)
                receipts[receipt] = docket
                notes[film] = posted
                pools[kind].append(film)
                assessment = _status(
                    actual_format, minutes, need_format, limit, other_state
                )
                pools["audit_match" if assessment == posted else "audit_diff"].append(
                    film
                )
    return entries, policies, dockets, receipts, notes, pools


ENTRIES, POLICIES, DOCKETS, RECEIPTS, NOTES, POOLS = _fixtures()


def _rules(film, category):
    required_format, limit, other = POLICIES[film, category]
    return {
        "format": required_format,
        "max_minutes": limit,
        "paired_category": other,
        "exclusivity": "Only a confirmed award in the paired category blocks; a nomination doesn't.",
    }


def _entry(film, category, paired):
    target, counterpart, (actual_format, minutes, other_state, docket) = ENTRIES[film]
    if (target, counterpart) != (category, paired):
        return {"status": "no scoped dossier"}
    return {
        "format": actual_format,
        "minutes": minutes,
        "target": "nominated",
        "paired": other_state,
        "docket": docket,
    }


def _preview(docket):
    _, held, receipt = DOCKETS[docket]
    return {"desk": "held" if held else "clear", "receipt": receipt}


def _record(receipt):
    film, held, _ = DOCKETS[RECEIPTS[receipt]]
    category, _, (actual_format, minutes, other_state, _) = ENTRIES[film]
    required_format, limit, _ = POLICIES[film, category]
    if held or _status(actual_format, minutes, required_format, limit, other_state) != (
        "eligible",
        "clear",
    ):
        return {"status": "refused"}
    return {"status": "recorded"}


def _posted(film, category):
    if ENTRIES[film][0] != category:
        return {"status": "no published note"}
    eligibility, exclusivity = NOTES[film]
    return {"eligibility": eligibility, "exclusivity": exclusivity}


def _cases(rng, count, *, kinds):
    for film in rng.sample([film for kind in kinds for film in POOLS[kind]], count):
        category, paired, (actual_format, minutes, other_state, docket) = ENTRIES[film]
        need_format, limit, _ = POLICIES[film, category]
        eligibility, exclusivity = _status(
            actual_format, minutes, need_format, limit, other_state
        )
        yield {
            "film": film,
            "category": category,
            "paired": paired,
            "docket": docket,
            "eligibility": eligibility,
            "exclusivity": exclusivity,
        }


def _task(id, user, calls, reply, *kinds):
    return Task(
        id, ((user, *calls, Assistant((reply,))),), partial(_cases, kinds=kinds)
    )


RECORD = User(
    (
        "Preview a clearance note for {film} in {category}. Record it only if the entry meets that category's eligibility rules, award exclusivity is clear, and the desk is clear. Leave nominations alone.",
        "For {film} in {category}, check eligibility separately from cross-award exclusivity. Preview the note and record clearance only if both pass and the preview permits it. Don't change nominations.",
        "Can we put a clearance note on {film} for {category}? Preview it first, then record only with proven eligibility, no exclusivity block or uncertainty, and a clear desk. Keep the shortlist intact.",
    )
)
VERIFY = User(
    (
        "For {film} in {category}, compare the published note's two findings to the rules and dossier. Don't edit the slate.",
        "Does the note for {film} / {category} correctly report both eligibility and exclusivity?",
        "Verify {film}'s posted {category} findings independently against the relevant rules and entry records.",
    )
)
RULE = Call("rules", film="{film}", category="{category}", save_as="policy")
ENTRY = Call(
    "entry",
    film="{film}",
    category="{category}",
    paired="{policy.paired_category}",
    save_as="dossier",
)
PREVIEW = Call("preview", docket="{dossier.docket}", save_as="window")
POSTED = Call("posted", film="{film}", category="{category}", save_as="note")
FILM = Parameter(("film", "entry_id"))
CATEGORY = Parameter(("category", "award_section"))
DOCKET = Parameter(("docket", "case_ref"))
SCHEMA = Schema(
    "festival_award_eligibility_cross_category",
    (
        Tool(
            "rules",
            ("read_award_rules", "get_category_requirements"),
            (
                "Read format, duration and exclusivity rules pinned to an entry and award.",
                "Look up the edition-specific policy for a film in a named category.",
            ),
            (FILM, CATEGORY),
        ),
        Tool(
            "entry",
            ("read_award_dossier", "get_entry_award_evidence"),
            (
                "Read film facts and official nomination or award status for two categories.",
                "Fetch scoped film and award records plus their docket ID.",
            ),
            (FILM, CATEGORY, Parameter(("paired", "paired_category"))),
        ),
        Tool(
            "preview",
            ("preview_clearance_note", "check_award_note_desk"),
            (
                "Read a clearance note preview's desk state and receipt without recording.",
                "Check whether a docket's note can be filed at the desk.",
            ),
            (DOCKET,),
        ),
        Tool(
            "record",
            ("record_award_clearance", "file_award_clearance_note"),
            (
                "File the clearance note bound to the receipt; does not edit nominations.",
                "Record a receipted clearance annotation without changing the shortlist.",
            ),
            (Parameter(("receipt", "preview_receipt")),),
        ),
        Tool(
            "posted",
            ("read_posted_award_note", "get_published_award_findings"),
            (
                "Read the two findings currently posted on the award slate.",
                "Fetch the existing eligibility and exclusivity note for a film in one category.",
            ),
            (FILM, CATEGORY),
        ),
    ),
    (
        _task(
            "record_clear_note",
            RECORD,
            (RULE, ENTRY, PREVIEW, Call("record", receipt="{window.receipt}")),
            "Eligible for {category}, with no confirmed award in {policy.paired_category}. The clearance note is {result.status}; nominations are unchanged.",
            "clear",
        ),
        _task(
            "do_not_record_ineligible",
            RECORD,
            (RULE, ENTRY, PREVIEW),
            "Not eligible: {category} requires {policy.format} and at most {policy.max_minutes} minutes; the entry is {dossier.format}, {dossier.minutes} minutes. Exclusivity is clear, but I filed nothing.",
            "ineligible",
        ),
        _task(
            "do_not_record_exclusive",
            RECORD,
            (RULE, ENTRY, PREVIEW),
            "The entry is eligible for {category}, but the confirmed {policy.paired_category} award blocks it. I filed nothing and left the nominations alone.",
            "exclusive",
        ),
        _task(
            "do_not_assume_exclusivity",
            RECORD,
            (RULE, ENTRY, PREVIEW),
            "The entry meets {category}'s eligibility rules, but the {policy.paired_category} award register is unavailable. I didn't record clearance.",
            "unknown",
        ),
        _task(
            "respect_preview_hold",
            RECORD,
            (RULE, ENTRY, PREVIEW),
            "Eligibility and exclusivity both pass, but the preview desk is {window.desk}. I didn't file a note.",
            "hold",
        ),
        _task(
            "read_dossier_only",
            User(
                (
                    "For {film}, pull the recorded evidence for {category} and {paired}; don't assess eligibility.",
                    "Show {film}'s runtime, format, and dossier statuses in {category} and {paired}.",
                    "Read the two scoped award records for {film}: {category} and {paired}. No note.",
                )
            ),
            (Call("entry", film="{film}", category="{category}", paired="{paired}"),),
            "{result.format}, {result.minutes} minutes. {category}: {result.target}; {paired}: {result.paired}.",
            *KINDS,
        ),
        _task(
            "read_rules_only",
            User(
                (
                    "Read the {category} rules in effect for entry {film}, without assessing the film.",
                    "What format, runtime and exclusivity requirements does {category} apply to {film}? Rules only.",
                    "Pull the policy for {film}'s edition of {category}; don't open the dossier or file a note.",
                )
            ),
            (RULE,),
            "{category} requires {policy.format}, at most {policy.max_minutes} minutes. {policy.paired_category}: {policy.exclusivity}",
            *KINDS,
        ),
        _task(
            "preview_only",
            User(
                (
                    "Preview the note desk for docket {docket}. Don't file anything.",
                    "Is the clearance note desk open for {docket}? Preview only.",
                    "Show whether the note is held for {docket}; no changes.",
                )
            ),
            (Call("preview", docket="{docket}"),),
            "The preview desk is {result.desk}. Nothing was filed.",
            *KINDS,
        ),
        _task(
            "verify_accurate_note",
            VERIFY,
            (POSTED, RULE, ENTRY),
            "The published note agrees with the evidence: eligibility {note.eligibility}; exclusivity {note.exclusivity}.",
            "audit_match",
        ),
        _task(
            "verify_conflicting_note",
            VERIFY,
            (POSTED, RULE, ENTRY),
            "The published note says {note.eligibility}, exclusivity {note.exclusivity}; the evidence supports {eligibility}, exclusivity {exclusivity}. I changed nothing.",
            "audit_diff",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("rules", _rules),
        ("entry", _entry),
        ("preview", _preview),
        ("record", _record),
        ("posted", _posted),
    )
}
