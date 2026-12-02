"""Keep local copy corrections separate from authorized issue errata."""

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


OUTCOMES = (
    "copy_changed",
    "copy_audit",
    "master_changed",
    "approval_scope",
    "approval_text",
    "posted",
    "issue_audit",
)
WORDINGS = (
    ("ivory", "cream", "white"),
    ("stapled", "sewn", "glued"),
    ("newsprint", "vellum", "kraft"),
    ("risograph", "letterpress", "offset"),
    ("map", "index", "glossary"),
    ("linen", "canvas", "cotton"),
)


def _files():
    rng = Random(49329)
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(OUTCOMES) * 230 * 7))
    for outcome in OUTCOMES:
        for _ in range(230):
            case, copy, master, other, release, local, erratum = (
                f"{ref:06x}" for ref in (next(refs) for _ in range(7))
            )
            old, new, alt = rng.choice(WORDINGS)
            yield (
                case,
                (
                    outcome,
                    old,
                    new,
                    {
                        "ref": copy,
                        "annotation": rng.choice((new, alt))
                        if outcome == "copy_changed"
                        else old,
                    },
                    {
                        "ref": master,
                        "wording": rng.choice((new, alt))
                        if outcome == "master_changed"
                        else old,
                    },
                    {
                        "ref": release,
                        "signed_for": other if outcome == "approval_scope" else master,
                        "wording": alt if outcome == "approval_text" else new,
                    },
                    local,
                    erratum,
                    old if outcome == "copy_audit" else new,
                    old if outcome == "issue_audit" else new,
                ),
            )


FILES = dict(_files())
READBACK = {
    key: {"observed": text}
    for file in FILES.values()
    for key, text in zip(file[6:8], file[8:10])
}


def _copy(case):
    return FILES[case][3]


def _master(case):
    return FILES[case][4]


def _release(case):
    return FILES[case][5]


def _write(case, scope, evidence, wording):
    _, old, new, copy, master, release, local, erratum, observed_copy, _ = FILES[case]
    if wording == new and copy["annotation"] == old:
        if scope == "copy" and evidence == copy["ref"]:
            return {"change": local, "recorded": wording}
        if (
            scope == "issue"
            and evidence == release["ref"]
            and observed_copy == new
            and master["wording"] == old
            and release["signed_for"] == master["ref"]
            and release["wording"] == wording
        ):
            return {"change": erratum, "recorded": wording}
    return {"status": "not recorded"}


def _audit(change_ref):
    return READBACK[change_ref]


def _cases(rng, count, *, outcome=None):
    pool = [
        case for case, file in FILES.items() if outcome is None or file[0] == outcome
    ]
    for case in rng.sample(pool, count):
        _, old, new, *_ = FILES[case]
        yield {"case": case, "old": old, "new": new}


CASE = Parameter(("case", "dossier"))
COPY = Call("copy", case="{case}", save_as="copy")
MASTER = Call("master", case="{case}", save_as="master")
RELEASE = Call("release", case="{case}", save_as="release")
LOCAL = Call(
    "write",
    case="{case}",
    scope="copy",
    evidence="{copy.ref}",
    wording="{new}",
    save_as="local",
)
FILE = Call(
    "write",
    case="{case}",
    scope="issue",
    evidence="{release.ref}",
    wording="{new}",
    save_as="file",
)
CORRECT = User(
    (
        "On {case}, change the copy note from '{old}' to '{new}' only if it still says '{old}'. Verify it. File an issue erratum only if that verifies, the master has the same error and its release signs off on '{new}'. Verify any erratum too.",
        "For {case}, correct and verify the copy's '{old}' to '{new}' if still present. Only after verification, post the same issue erratum if the master says '{old}' and its signed release authorizes '{new}'. Check the posted wording separately.",
        "Case {case}: correct '{old}' to '{new}' at copy scope if unchanged, then read it back. Publish that erratum only after a match and only with the same master error and a signed release for that master and wording. Read back the publication.",
    )
)


def _conditional(outcome):
    trace = (CORRECT, COPY)
    if outcome != "copy_changed":
        trace += (
            LOCAL,
            Call("audit", change_ref="{local.change}", save_as="local_view"),
        )
    if outcome not in ("copy_changed", "copy_audit"):
        trace += (MASTER,)
    if outcome in ("approval_scope", "approval_text", "posted", "issue_audit"):
        trace += (RELEASE,)
    if outcome in ("posted", "issue_audit"):
        trace += (FILE, Call("audit", change_ref="{file.change}", save_as="issue_view"))
    reply = {
        "copy_changed": "The copy says '{copy.annotation}', not '{old}'. Neither record changed.",
        "copy_audit": "Copy change {local.change} recorded '{local.recorded}', but readback shows '{local_view.observed}'. No erratum filed.",
        "master_changed": "Copy corrected and verified. The master says '{master.wording}', not '{old}', so no erratum.",
        "approval_scope": "Copy corrected and verified. The release names {release.signed_for}, not master {master.ref}; no erratum.",
        "approval_text": "Copy corrected and verified. The release covers '{release.wording}', not '{new}'; no erratum.",
        "posted": "Copy verified; erratum {file.change} also reads back as '{issue_view.observed}', matching the filing.",
        "issue_audit": "Copy verified. Erratum {file.change} records '{file.recorded}', but the issue readback shows '{issue_view.observed}': not verified.",
    }[outcome]
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="zine_exchange_copy_annotation_propagation",
    offer_all_tools=True,
    tools=(
        Tool(
            "copy",
            ("read_copy_note", "get_copy_annotation"),
            (
                "Read the annotation on the individual copy.",
                "Fetch localized wording, not the master text.",
            ),
            (CASE,),
        ),
        Tool(
            "master",
            ("read_issue_wording", "get_master_note"),
            (
                "Read wording on the issue master and its revision ref.",
                "Fetch edition text independently of a copy.",
            ),
            (CASE,),
        ),
        Tool(
            "release",
            ("read_erratum_release", "get_signed_clearance"),
            (
                "Read signed wording and the master revision it covers.",
                "Fetch release scope and its authorized text.",
            ),
            (CASE,),
        ),
        Tool(
            "write",
            ("record_zine_correction", "file_wording_change"),
            (
                "Write copy or issue scope using the copy ref or signed release ref respectively.",
                "Record wording at copy scope with copy evidence, or issue scope with signed clearance.",
            ),
            (
                CASE,
                Parameter(("scope", "level")),
                Parameter(("evidence", "source_ref")),
                Parameter(("wording", "text")),
            ),
        ),
        Tool(
            "audit",
            ("read_corrected_proof", "look_up_change_proof"),
            (
                "Read independently transcribed proof wording by change receipt.",
                "Fetch what the proof shows, not the filed wording.",
            ),
            (Parameter(("change_ref", "receipt")),),
        ),
    ),
    tasks=(
        *(_conditional(outcome) for outcome in OUTCOMES),
        Task(
            "copy_only",
            (
                (
                    User(
                        (
                            "Replace the copy annotation in {case} with '{new}'. Verify it, but don't touch the issue.",
                            "Set the single-copy note on {case} to '{new}' and read it back. No issue erratum.",
                            "For {case}, put '{new}' on this copy only. Check the proof; do not publish the change.",
                        )
                    ),
                    COPY,
                    LOCAL,
                    Call("audit", change_ref="{local.change}", save_as="local_view"),
                    Assistant(
                        (
                            "Copy change {local.change} reads back as '{local_view.observed}'. The issue is unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="posted"),
        ),
        Task(
            "master_note",
            (
                (
                    User(
                        (
                            "Read the master wording for {case}, without applying changes.",
                            "For {case}, what does the edition record say, as opposed to any individual copy?",
                            "Find the current issue-level wording on {case}; leave it alone.",
                        )
                    ),
                    MASTER,
                    Assistant(("Master {master.ref} says '{master.wording}'.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "release_only",
            (
                (
                    User(
                        (
                            "On {case}, what wording and master did the editor sign for? No posting.",
                            "Find the exact authorized text and its scope for {case}; don't publish yet.",
                            "Look at the signed release alone for {case}. What master and wording does it clear?",
                        )
                    ),
                    RELEASE,
                    Assistant(
                        (
                            "Release {release.ref} clears '{release.wording}' for master {release.signed_for}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("copy", _copy),
        ("master", _master),
        ("release", _release),
        ("write", _write),
        ("audit", _audit),
    )
}
