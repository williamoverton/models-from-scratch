"""Apply toy donor permissions to individual fields of an unsent display preview."""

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
    rng = Random(38715)
    releases, previews, index = {}, {}, {}
    pools = {key: [] for key in ("clean", "story", "sent", "missing", "wrong_object")}
    for status in pools:
        for _ in range(400):
            item = f"A{rng.getrandbits(40):010x}"
            draft = f"D{rng.getrandbits(40):010x}"
            garment = rng.choice(("mittens", "jacket", "scarf", "apron", "vest", "cap"))
            credit = rng.choice(("source-credit", "collection-credit", "object-credit"))
            releases[item] = {
                "credit": credit if status != "missing" else "unrecorded",
                "identity_fields": "omit",
                "draft": draft,
            }
            index[item] = {"object": garment, "preview": draft}
            # The preview store describes content flags, not the release's permitted fields.
            previews[draft] = {
                "accession": item,
                "state": "sent" if status == "sent" else "unsent",
                "story": "identifying"
                if status in ("story", "sent")
                else "object only",
                "identity_fields": rng.choice(
                    ("donor tag", "contact flag", "donor tag and contact flag")
                ),
            }
            pools[status].append(item)
    for item, other in zip(pools["wrong_object"], pools["story"], strict=True):
        releases[item]["draft"] = index[other]["preview"]
    return releases, previews, index, pools


RELEASES, PREVIEWS, INDEX, POOLS = _fixtures()


def _release(accession):
    return RELEASES[accession]


def _inspect(preview):
    return PREVIEWS[preview]


def _index(accession):
    return INDEX[accession]


def _stage(accession, preview, credit):
    scan = PREVIEWS[preview]
    release = RELEASES[accession]
    if (
        scan["accession"] != accession
        or release["draft"] != preview
        or scan["state"] != "unsent"
        or scan["story"] != "object only"
        or credit == "unrecorded"
        or credit != release["credit"]
    ):
        return {"status": "not staged"}
    return {
        "status": "staged unsent",
        "kept": "object story",
        "credit": credit,
        "identity_fields": "omitted",
    }


def _hold(accession, preview):
    scan = PREVIEWS[preview]
    if (
        scan["accession"] != accession
        or RELEASES[accession]["draft"] != preview
        or scan["state"] != "unsent"
        or scan["story"] != "identifying"
    ):
        return {"status": "not held"}
    return {"status": "held", "scope": "identifying story and unsent preview"}


def _cases(rng, count, *, status=None):
    pool = POOLS[status] if status else tuple(RELEASES)
    for item in rng.sample(pool, count):
        yield {"item": item, "draft": INDEX[item]["preview"]}


TRIAGE = User(
    (
        "Triage {item}: stage a corrected unsent preview with approved object credit if the story isn't identifying; omit donor fields. If the story identifies the donor, hold just that story and its unsent preview. Don't touch sent material or stage without a release.",
        "For {item}, fix the unsent preview only: keep the approved credited object story, remove identity fields. If the story itself identifies the donor, put only that story and the unsent preview on hold. No staging without recorded approval.",
        "Process the draft for {item}. Stage an approved object-only story with its allowed credit and no donor fields, or hold the identifying story and its unsent preview. Leave sent copies alone and don't stage unapproved copy.",
    )
)


def _triage(status):
    steps = (
        TRIAGE,
        Call("release", accession="{item}", save_as="permission"),
        Call("inspect", preview="{permission.draft}", save_as="scan"),
    )
    if status == "clean":
        steps += (
            Call(
                "stage",
                accession="{item}",
                preview="{permission.draft}",
                credit="{permission.credit}",
            ),
        )
        reply = "Staged, not sent. Kept the object story with {result.credit} and omitted the donor identity fields."
    elif status == "story":
        steps += (Call("hold", accession="{item}", preview="{permission.draft}"),)
        reply = "Held only the identifying story and its unsent preview. The object record and release weren't changed."
    elif status == "sent":
        reply = "The identifying story is in a sent preview. I did not stage or hold anything; that copy is outside the requested scope."
    elif status == "wrong_object":
        reply = "The linked preview belongs to {scan.accession}, not {item}. I didn't stage or hold a preview for the wrong object."
    else:
        reply = "The story is object-only, but no credit approval is recorded. I didn't stage or hold the preview."
    return Task(
        status, ((*steps, Assistant((reply,))),), partial(_cases, status=status)
    )


def _read_task(task_id, prompts, call, reply):
    return Task(task_id, ((User(prompts), call, Assistant((reply,))),), _cases)


ACCESSION = Parameter(("accession", "object_ref"))
PREVIEW = Parameter(("preview", "draft_ref"))
SCHEMA = Schema(
    id="clothing_donation_display_donor_anonymity_field_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "release",
            ("read_story_release", "donation_permissions"),
            (
                "Read allowed object credit, donor field rules and linked preview.",
                "Look up the field-level release by accession.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "inspect",
            ("scan_label_preview", "preview_identity_flags"),
            (
                "Inspect sent state and identity flags without returning text.",
                "Read a preview's story and field classifications.",
            ),
            (PREVIEW,),
        ),
        Tool(
            "index",
            ("lookup_display_object", "find_donation_preview"),
            (
                "Find object kind and preview reference, not consent.",
                "Read the accession's display index entry.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "stage",
            ("stage_anonymous_copy", "save_unsent_object_label"),
            (
                "Stage corrected copy with allowed object credit and no identity fields.",
                "Save approved object-only text as an unsent preview.",
            ),
            (ACCESSION, PREVIEW, Parameter(("credit", "allowed_credit"))),
        ),
        Tool(
            "hold",
            ("hold_identifying_preview", "isolate_story_draft"),
            (
                "Hold only the identifying story and its unsent preview.",
                "Put an unsent identifying preview and story on hold; no public changes.",
            ),
            (ACCESSION, PREVIEW),
        ),
    ),
    tasks=(
        *(_triage(status) for status in POOLS),
        _read_task(
            "scope_request",
            (
                "Make {item} anonymous. I haven't decided which copy to change; first tell me what the release permits.",
                "Check what credit and donor fields are cleared for {item}. Don't edit any copy yet.",
                "Before we change anything on {item}, read the permission for object credit and identity fields.",
            ),
            Call("release", accession="{item}"),
            "Object credit: {result.credit}. Donor identity fields: {result.identity_fields}. No preview changed.",
        ),
        _read_task(
            "preview_flags",
            (
                "Check whether preview {draft} was sent and which parts are flagged, without showing the text.",
                "Scan {draft} for donor fields and story identification; give me the delivery state too.",
                "Is {draft} still unsent? List its identity flags without exposing any values.",
            ),
            Call("inspect", preview="{draft}"),
            "{result.state}; story: {result.story}; donor fields flagged: {result.identity_fields}.",
        ),
        _read_task(
            "find_preview",
            (
                "Which garment and preview are filed under {item}? Just the index.",
                "Find the exact preview reference and garment for {item}; don't inspect the label.",
                "Look up {item} in the display index and give me the garment and draft ID.",
            ),
            Call("index", accession="{item}"),
            "{result.object}: preview {result.preview}.",
        ),
    ),
)

SIMULATIONS = {
    "release": (direct_case, _release),
    "inspect": (direct_case, _inspect),
    "index": (direct_case, _index),
    "stage": (direct_case, _stage),
    "hold": (direct_case, _hold),
}
