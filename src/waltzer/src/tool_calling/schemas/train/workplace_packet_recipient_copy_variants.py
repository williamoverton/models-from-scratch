"""Assemble local recipient manifests by intersecting directory and file scope."""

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


def _fixtures():
    rng = Random(89431)
    people, packets, saved, pools = (
        {},
        {},
        {},
        {
            key: []
            for key in (
                "staff",
                "guest",
                "unresolved",
                "match",
                "drift",
            )
        },
    )
    for role in ("staff", "guest", "unresolved"):
        for _ in range(224):
            packet, person, copy = (
                f"{prefix}-{rng.randrange(1 << 36):09x}" for prefix in ("P", "R", "C")
            )
            people[person] = role
            topic = rng.choice(
                ("Workshop", "Office move", "Open day", "Shift briefing")
            )
            common = rng.sample(
                ("agenda", "map", "schedule", "summary"), rng.randint(1, 3)
            )
            staff = rng.sample(("checklist", "setup", "handover"), rng.randint(1, 2))
            guests = rng.sample(
                ("visitor-guide", "directions", "faq"), rng.randint(0, 2)
            )
            files = (
                dict.fromkeys(common, "all")
                | dict.fromkeys(staff, "staff")
                | dict.fromkeys(guests, "guest")
            )
            packets[packet] = {"title": topic, "files": files}
            row = {"packet": packet, "person": person, "copy": copy}
            pools[role].append(row)
            if role == "unresolved":
                continue
            archived = common + (staff if role == "staff" else guests)
            case = rng.choice(
                ("match", "match", "match", "missing", "wrong", "duplicate")
            )
            if case == "missing":
                archived.pop(rng.randrange(len(archived)))
            elif case == "wrong":
                archived[rng.randrange(len(archived))] = "old-insert"
            elif case == "duplicate":
                archived.append(rng.choice(archived))
            rng.shuffle(archived)
            saved[copy] = (packet, person, tuple(archived))
            pools["match" if case == "match" else "drift"].append(row)
    return people, packets, saved, pools


PEOPLE, PACKETS, SAVED, POOLS = _fixtures()


def _cases(rng, count, *, pool):
    rows = POOLS[pool]
    yield from (rng.choice(rows) for _ in range(count))


def _role(person):
    return {"role": PEOPLE[person]}


def _access(packet, role):
    if role not in ("staff", "guest"):
        return {"status": "role not resolved"}
    files = PACKETS[packet]["files"]
    return {
        "allowed": ", ".join(
            sorted(name for name, scope in files.items() if scope in ("all", role))
        )
    }


def _draft(packet, person, files):
    allowed = _access(packet, PEOPLE[person]).get("allowed")
    if allowed is None or files != allowed:
        return {"status": "not drafted"}
    return {"manifest": files, "status": "local draft only"}


def _verify(copy, packet, person, expected):
    stored_packet, stored_person, files = SAVED[copy]
    allowed_ids = [file_id.strip() for file_id in expected.split(",")]
    matches = (
        stored_packet == packet
        and stored_person == person
        and len(allowed_ids) == len(set(allowed_ids))
        and sorted(files) == sorted(allowed_ids)
    )
    return {"status": "matches" if matches else "differs"}


def _cover(packet):
    return {"title": PACKETS[packet]["title"]}


BUILD = User(
    (
        "Draft a local copy manifest for {person} from {packet}. Don't send it.",
        "Using {person}'s access, prepare the file list for {packet} as a draft only.",
        "Make {person}'s local manifest for {packet}; include common files and only permitted extras.",
    )
)
AUDIT = User(
    (
        "Does saved copy {copy} match what {person} may receive from {packet}? Verify only.",
        "Check {copy} against current access for {person} on {packet}; don't replace or send it.",
        "Compare archived manifest {copy} with the allowed file list for {person} in {packet}.",
    )
)
ROLE = Call("role", person="{person}", save_as="directory")
ACCESS = Call("access", packet="{packet}", role="{directory.role}", save_as="scopes")


def _task(task_id, pool, *trace):
    return Task(task_id, (trace,), partial(_cases, pool=pool))


def _build(role):
    if role == "unresolved":
        tail = (
            Assistant(
                (
                    "The directory doesn't resolve this recipient's role. I left the manifest undrafted; please confirm the recipient.",
                )
            ),
        )
    else:
        tail = (
            ACCESS,
            Call(
                "draft", packet="{packet}", person="{person}", files="{scopes.allowed}"
            ),
            Assistant(
                ("Local draft for {person}: {result.manifest}. Nothing was sent.",)
            ),
        )
    return _task(f"draft_{role}", role, BUILD, ROLE, *tail)


def _audit(pool):
    answer = (
        "The saved copy matches the allowed manifest. I didn't change it."
        if pool == "match"
        else "The saved copy differs from the allowed manifest. Don't use it as-is; I didn't change it."
    )
    return _task(
        f"verify_{pool}",
        pool,
        AUDIT,
        ROLE,
        ACCESS,
        Call(
            "verify",
            copy="{copy}",
            packet="{packet}",
            person="{person}",
            expected="{scopes.allowed}",
        ),
        Assistant((answer,)),
    )


PACKET = Parameter(("packet", "bundle"))
PERSON = Parameter(("person", "recipient_ref"))
ROLE_PARAM = Parameter(("role", "audience"))
SCHEMA = Schema(
    id="workplace_packet_recipient_copy_variants",
    offer_all_tools=True,
    tools=(
        Tool(
            "role",
            ("recipient_role", "directory_scope"),
            (
                "Resolve the recipient's current role.",
                "Read a person's audience from the directory.",
            ),
            (PERSON,),
        ),
        Tool(
            "access",
            ("allowed_files", "audience_files"),
            (
                "List common and role-allowed file identifiers.",
                "Read attachment scope for a packet and role.",
            ),
            (PACKET, ROLE_PARAM),
        ),
        Tool(
            "draft",
            ("draft_copy_manifest", "write_local_manifest"),
            (
                "Draft a local manifest for a recipient; never send.",
                "Record allowed file IDs in an unsent draft.",
            ),
            (PACKET, PERSON, Parameter(("files", "file_ids"))),
        ),
        Tool(
            "verify",
            ("compare_saved_copy", "audit_copy_manifest"),
            (
                "Compare a stored copy with the expected recipient and file list.",
                "Check saved manifest membership without modifying it.",
            ),
            (
                Parameter(("copy", "archive_ref")),
                PACKET,
                PERSON,
                Parameter(("expected", "allowed_ids")),
            ),
        ),
        Tool(
            "cover",
            ("packet_cover", "packet_title"),
            (
                "Read the cover title only.",
                "Read public cover metadata, not attachments.",
            ),
            (PACKET,),
        ),
    ),
    tasks=(
        *(_build(role) for role in ("staff", "guest", "unresolved")),
        *(_audit(pool) for pool in ("match", "drift")),
        _task(
            "role_files_only",
            "guest",
            User(
                (
                    "Which file IDs are allowed for guests in {packet}? No draft.",
                    "List the guest-visible files in {packet} only.",
                    "Show file scope for role guest on {packet}.",
                )
            ),
            Call("access", packet="{packet}", role="guest"),
            Assistant(("Guest files: {result.allowed}.",)),
        ),
        _task(
            "cover_only",
            "staff",
            User(
                (
                    "What title is on {packet}'s cover?",
                    "Read just the cover title of {packet}.",
                    "Give me the title as printed on {packet}.",
                )
            ),
            Call("cover", packet="{packet}"),
            Assistant(("Cover title: {result.title}.",)),
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("role", _role),
        ("access", _access),
        ("draft", _draft),
        ("verify", _verify),
        ("cover", _cover),
    )
}
