"""Verify fixture scope and attach a note to one exact maintenance record."""

from hashlib import blake2s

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


def _cases(rng, count, *, agrees=True, matches_scope=True):
    for _ in range(count):
        kind = rng.choice(("sink tap", "entry latch", "wall vent", "ceiling light"))
        side, other_side = rng.sample(("east", "west", "upper", "lower"), 2)
        location, other = f"{side} {kind}", f"{other_side} {kind}"
        first, second = rng.sample(range(100, 999), 2)
        ref, other_ref = f"F{first}", f"F{second}"
        scope = rng.choice(("shared", "private"))
        other_scope = "private" if scope == "shared" else "shared"
        registered_ref, registered_scope = ref, scope
        if not agrees:
            if rng.choice((True, False)):
                registered_ref = other_ref
            else:
                registered_scope = other_scope
        rows = [f"{location}: {ref} / {scope}", f"{other}: {other_ref} / {other_scope}"]
        rng.shuffle(rows)
        note = {
            "sink tap": "handle loose",
            "entry latch": "sticks when closing",
            "wall vent": "cover rattles",
            "ceiling light": "flickers at startup",
        }[kind]
        receipts = rng.choice(("photo on file", "inspection note", "none"))
        yield {
            "kind": kind,
            "location": location,
            "required_scope": scope if matches_scope else other_scope,
            "index": "; ".join(rows),
            "register": f"{registered_ref} marked {registered_scope}",
            "note": note,
            "ref": ref,
            "receipts": f"{ref}: {receipts}; {other_ref}: access note",
        }


def _conflicts(rng, count):
    yield from _cases(rng, count, agrees=False)


def _wrong_scope(rng, count):
    yield from _cases(rng, count, matches_scope=False)


def _find_fixture(label, index):
    matches = []
    for row in index.split("; "):
        location, entry = row.split(": ")
        if location == label or location.endswith(f" {label}"):
            matches.append((location, entry))
    if len(matches) == 1:
        return {"record_key": matches[0][1]}
    return {"locations": " and ".join(location for location, _ in matches)}


def _read_register(register):
    ref, scope = register.split(" marked ")
    return {"scope_key": f"{ref} / {scope}"}


def _verify_scope(record_key, scope_key, required_scope):
    ref, scope = record_key.split(" / ")
    listed_ref, listed_scope = scope_key.split(" / ")
    if ref != listed_ref:
        return {"reason": f"The register names {listed_ref}, not {ref}."}
    if scope != listed_scope:
        return {"reason": f"The index says {scope}; the register says {listed_scope}."}
    if scope != required_scope:
        return {
            "reason": f"Both sources show {scope}, not the requested {required_scope} scope."
        }
    return {"verified_record": ref}


def _attach_note(record, note):
    receipt = blake2s(f"{record}: {note}".encode(), digest_size=4).hexdigest()
    return {"record": record, "attachment": receipt}


def _read_attachments(record, receipts):
    entries = dict(part.split(": ", 1) for part in receipts.split("; "))
    return {"listed": entries.get(record, "record not listed")}


def _p(name, alias):
    return Parameter((name, alias))


TOOLS = (
    Tool(
        "find",
        ("find_fixture_record", "match_fixture_location"),
        (
            "Find fixture records by location in an index.",
            "Resolve one fixture or report multiple candidate locations.",
        ),
        (_p("label", "fixture_location"), _p("index", "fixture_index")),
    ),
    Tool(
        "register",
        ("read_scope_register", "extract_ownership_entry"),
        (
            "Extract the record and scope from the responsibility register.",
            "Read shared or private scope as documented in the register.",
        ),
        (_p("register", "responsibility_line"),),
    ),
    Tool(
        "verify",
        ("verify_fixture_scope", "check_fixture_responsibility"),
        (
            "Compare index and register keys against the requested scope.",
            "Verify fixture identity and required scope across two sources.",
        ),
        (
            _p("record_key", "index_key"),
            _p("scope_key", "register_key"),
            _p("required_scope", "requested_scope"),
        ),
    ),
    Tool(
        "attach",
        ("attach_fixture_note", "file_maintenance_observation"),
        (
            "Attach the authorized note to the verified record ID.",
            "Save a maintenance note to one exact fixture record.",
        ),
        (_p("record", "fixture_id"), _p("note", "attachment_text")),
    ),
    Tool(
        "attachments",
        ("list_fixture_attachments", "read_attached_notes"),
        (
            "Read existing attachments for an exact fixture ID.",
            "Look up filed notes in an attachment list without changing it.",
        ),
        (_p("record", "fixture_id"), _p("receipts", "attachment_index")),
    ),
)

FIND = Call("find", label="{location}", index="{index}", save_as="fixture")
REGISTER = Call("register", register="{register}", save_as="ownership")
VERIFY = Call(
    "verify",
    record_key="{fixture.record_key}",
    scope_key="{ownership.scope_key}",
    required_scope="{required_scope}",
    save_as="verified",
)
FILE_IF_VERIFIED = User(
    (
        "Attach '{note}' to {location} only if the index ({index}) and register ({register}) both confirm that exact fixture is {required_scope}.",
        "File '{note}' under {location} if both sources agree on its record and {required_scope} scope. Index: {index}. Register: {register}.",
        "If you can verify the {required_scope} record for {location}, attach '{note}' to it. Use index {index} and register {register}.",
    )
)
NO_ATTACHMENT = Assistant(
    ("{verified.reason} I left the maintenance records unchanged.",)
)

SCHEMA = Schema(
    "home_maintenance_shared_fixture_scope",
    TOOLS,
    (
        Task(
            "identify_location",
            (
                (
                    User(
                        (
                            "Which index record belongs to {location}? {index}. Don't attach anything.",
                            "Find the exact fixture key for {location} in {index}.",
                            "Read the record ID and indexed scope for {location}: {index}.",
                        )
                    ),
                    FIND,
                    Assistant(("Index record / scope: {fixture.record_key}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_independent_scope",
            (
                (
                    User(
                        (
                            "What does this responsibility line say? {register}. Don't infer anything beyond the register.",
                            "Read the fixture ID and scope in the ownership register: {register}.",
                            "Which fixture and scope are named in this register entry? {register}.",
                        )
                    ),
                    REGISTER,
                    Assistant(("Register record / scope: {ownership.scope_key}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_attachments",
            (
                (
                    User(
                        (
                            "What attachments are already listed for {ref}? List: {receipts}.",
                            "Read the existing notes under record {ref}, no edits. Export: {receipts}.",
                            "Check only what is filed under {ref} in this attachment list: {receipts}.",
                        )
                    ),
                    Call("attachments", record="{ref}", receipts="{receipts}"),
                    Assistant(("Existing attachments for {ref}: {result.listed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "attach_when_verified",
            (
                (
                    FILE_IF_VERIFIED,
                    FIND,
                    REGISTER,
                    VERIFY,
                    Call("attach", record="{verified.verified_record}", note="{note}"),
                    Assistant(
                        (
                            "Attached '{note}' to {result.record} ({required_scope}). Attachment {result.attachment}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "do_not_attach_conflict",
            ((FILE_IF_VERIFIED, FIND, REGISTER, VERIFY, NO_ATTACHMENT),),
            _conflicts,
        ),
        Task(
            "do_not_attach_wrong_scope",
            ((FILE_IF_VERIFIED, FIND, REGISTER, VERIFY, NO_ATTACHMENT),),
            _wrong_scope,
        ),
        Task(
            "ambiguous_fixture",
            (
                (
                    User(
                        (
                            "Attach '{note}' to the {kind}. Fixture index: {index}.",
                            "Please file '{note}' under the {kind} in this index: {index}.",
                            "Log '{note}' against the {kind}. These are the indexed fixtures: {index}.",
                        )
                    ),
                    Call("find", label="{kind}", index="{index}", save_as="fixture"),
                    Assistant(
                        (
                            "The index lists {fixture.locations}. Which one should get the note? I haven't attached it.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "find": (direct_case, _find_fixture),
    "register": (direct_case, _read_register),
    "verify": (direct_case, _verify_scope),
    "attach": (direct_case, _attach_note),
    "attachments": (direct_case, _read_attachments),
}
