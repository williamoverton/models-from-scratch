"""Resolve fictional joint award credits without changing awards."""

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


SCOPES = ("works", "makers", "collective")
WORKS = (
    "Rill",
    "Drift Cup",
    "Fog Jar",
    "Pond Rim",
    "Chalk Bowl",
    "Red Hollow",
    "Thimble",
    "Finch Vase",
)
MAKERS = (
    "Ada Lin",
    "Remy Pike",
    "Ona Vale",
    "Ivo Finch",
    "Nia Moss",
    "Bo Carr",
    "Mara Reed",
    "Kit Lowe",
)
STUDIOS = ("Tin Heron", "Low Arch", "Silt Room", "Blue Fen", "Day Kiln", "Fern Row")


def _build():
    rng = Random(28353)
    notices, entries, captions = {}, {}, {}
    notices_ids = rng.sample(range(1000, 9999), 720)
    entry_ids = rng.sample(range(1000, 9999), 720)
    for notice_num, entry_num in zip(notices_ids, entry_ids, strict=True):
        notice, entry = f"N{notice_num}", f"E{entry_num}"
        works = rng.sample(WORKS, 2)
        makers = rng.sample(MAKERS, 2)
        studio = rng.choice(STUDIOS)
        entries[entry] = {
            "entry": entry,
            "works": " / ".join(works),
            "makers": " / ".join(makers),
            "collective": studio,
        }
        scope = rng.choice(SCOPES)
        target = entries[entry][scope]
        if rng.randrange(4) == 0:
            if scope == "works":
                target = " / ".join(
                    (
                        works[0],
                        rng.choice([item for item in WORKS if item not in works]),
                    )
                )
            elif scope == "makers":
                target = makers[0]
            else:
                target = rng.choice([item for item in STUDIOS if item != studio])
        notices[notice] = {
            "notice": notice,
            "entry": entry,
            "scope": scope,
            "recipients": target,
        }
        caption_scope = rng.choice((scope, scope, *SCOPES))
        captions[notice] = {
            "scope": caption_scope,
            "recipients": entries[entry][caption_scope],
        }
    return notices, entries, captions


NOTICES, ENTRIES, CAPTIONS = _build()


def _notice(notice):
    return NOTICES[notice]


def _entry(entry):
    return ENTRIES[entry]


def _caption(notice):
    return CAPTIONS[notice]


def _scope(notice):
    record = NOTICES[notice]
    return {"entry": record["entry"], "scope": record["scope"]}


def _proof(notice, entry):
    record = NOTICES[notice]
    if entry != record["entry"]:
        return {"finding": "Hold: the register is for a different entry."}
    scope = record["scope"]
    if record["recipients"] != ENTRIES[entry][scope]:
        return {
            "finding": f"Hold {scope} credit: the notice and register name different recipients."
        }
    return {"finding": f"Proof ({scope}): {record['recipients']}."}


def _cases(rng, count):
    for notice in rng.sample(tuple(NOTICES), count):
        n, c = NOTICES[notice], CAPTIONS[notice]
        if n["scope"] != c["scope"]:
            comparison = "The saved caption switches recipient scope."
        elif n["recipients"] != c["recipients"]:
            comparison = "The scope matches, but the saved recipients differ."
        else:
            comparison = "The saved caption matches the notice scope and recipients."
        yield {"notice": notice, "entry": n["entry"], "comparison": comparison}


def _task(task_id, prompts, calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


NOTICE = Parameter(("notice", "notice_id"))
ENTRY = Parameter(("entry", "entry_ref"))
READ = Call("notice", save_as="issued", notice="{notice}")
REGISTER = Call("entry", save_as="roster", entry="{entry}")
LINKED = Call("entry", save_as="roster", entry="{issued.entry}")
CAPTION = Call("caption", save_as="saved", notice="{notice}")
SCOPE = Call("scope", save_as="kind", notice="{notice}")
PROOF = Call("proof", save_as="draft", notice="{issued.notice}", entry="{roster.entry}")

SCHEMA = Schema(
    "pottery_show_award_joint_recipient_scope",
    (
        Tool(
            "notice",
            ("read_award_notice", "notice_recipients"),
            (
                "Read the issued recipient scope and names.",
                "Look up the award notice as written.",
            ),
            (NOTICE,),
        ),
        Tool(
            "entry",
            ("read_entry_register", "entry_attribution"),
            (
                "Read works, credited makers and studio for one entry.",
                "Find the entry's independent roster.",
            ),
            (ENTRY,),
        ),
        Tool(
            "caption",
            ("read_saved_award_caption", "archived_recipient_line"),
            (
                "Read the saved caption scope and names.",
                "Find the previously typeset credit.",
            ),
            (NOTICE,),
        ),
        Tool(
            "scope",
            ("lookup_notice_scope", "notice_scope_index"),
            (
                "Find a notice's entry and scope, without names.",
                "Look up whether the notice credits works, makers or a collective.",
            ),
            (NOTICE,),
        ),
        Tool(
            "proof",
            ("preview_recipient_credit", "proof_joint_award_line"),
            (
                "Proof a credit from an issued notice and exact entry. Hold upon disagreement.",
                "Compare notice and roster for a draft credit; never publish.",
            ),
            (NOTICE, ENTRY),
        ),
    ),
    (
        _task(
            "as_issued",
            (
                "Who or what does notice {notice} actually name? Use the issued wording, not the caption.",
                "Read {notice}; I need the scope and recipients printed on the notice.",
                "Tell me exactly what {notice} awarded credit to, as issued.",
            ),
            (READ,),
            "Issued for {issued.scope}: {issued.recipients}.",
        ),
        _task(
            "entry_roster",
            (
                "For entry {entry}, list the pieces, their makers, and the studio separately.",
                "Pull the registered attribution for {entry}, not an award notice.",
                "What names are on entry {entry}'s own register? Separate works, makers and studio.",
            ),
            (REGISTER,),
            "Works: {roster.works}. Makers: {roster.makers}. Studio: {roster.collective}.",
        ),
        _task(
            "saved_line",
            (
                "Read the saved credit for notice {notice}; don't refresh it.",
                "What scope and names did the old caption use for {notice}?",
                "Show me what was typeset for {notice}, not what ought to be there.",
            ),
            (CAPTION,),
            "The saved caption credits {saved.scope}: {saved.recipients}.",
        ),
        _task(
            "uncommissioned_proof",
            (
                "I might ask for a credit proof later. For {notice}, just find the scope and linked entry now.",
                "Before I sign off on wording, classify {notice} by recipient type and find its entry. No draft yet.",
                "Index lookup only for {notice}: which entry and kind of recipient? Hold off on caption text.",
            ),
            (SCOPE,),
            "Scope: {kind.scope}. Entry: {kind.entry}. No credit drafted.",
        ),
        _task(
            "proof_credit",
            (
                "Proof a credit for {notice} against its entry roster. Hold if the exact recipients don't match.",
                "Draft the line for {notice} only if its own scope and names agree with the registered entry.",
                "Use the notice {notice} and its linked register to preview a credit, not publish it.",
            ),
            (READ, LINKED, PROOF),
            "{draft.finding}",
        ),
        _task(
            "audit_caption",
            (
                "Does the saved caption for {notice} match both the scope and the names in the issued notice?",
                "Check the typeset credit on {notice} against what was actually issued. Don't revise anything.",
                "Compare the archive and notice for {notice}; flag a different recipient type or different names.",
            ),
            (CAPTION, READ),
            "{comparison} Issued: {issued.scope}, {issued.recipients}. Saved: {saved.scope}, {saved.recipients}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("notice", _notice),
        ("entry", _entry),
        ("caption", _caption),
        ("scope", _scope),
        ("proof", _proof),
    )
}
