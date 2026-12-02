"""Use a translated label title only when its wording is authorized as a title."""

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


_PROFILES = (
    "ready",
    "gloss_only",
    "wrong_locale",
    "unsigned",
    "unmatched_signoff",
    "unchanged",
)
_EDITIONS = (
    (
        "Against the Current",
        "French",
        "À contre-courant",
        "Contre le courant",
        "Remonter le fleuve",
    ),
    (
        "After the Rain",
        "French",
        "Après la pluie",
        "Quand la pluie cesse",
        "Le sol après l'averse",
    ),
    (
        "Wind Fold",
        "French",
        "Pli du vent",
        "Repli du vent",
        "Un pli dessiné par le vent",
    ),
    (
        "Stone Choir",
        "Spanish",
        "Coro de piedra",
        "Coro pétreo",
        "Piedras que parecen cantar",
    ),
    (
        "The Long Shadow",
        "Spanish",
        "La sombra larga",
        "La larga sombra",
        "La sombra al atardecer",
    ),
    (
        "Blue Crossing",
        "Spanish",
        "Cruce azul",
        "Travesía azul",
        "Un paso pintado de azul",
    ),
)


def _records():
    rng = Random(23971)
    profiles = list(_PROFILES) * 192
    rng.shuffle(profiles)
    refs = iter(rng.sample(range(0x10000, 0x100000), 4 * len(profiles)))
    for profile in profiles:
        label, proposal, signoff, accession = (f"{next(refs):05X}" for _ in range(4))
        original, language, title, alternate, gloss = rng.choice(_EDITIONS)
        other_language = "Spanish" if language == "French" else "French"
        wording = gloss if profile == "gloss_only" else title
        label_copy = {
            "language": other_language if profile == "wrong_locale" else language,
            "display_title": title if profile == "unchanged" else original,
            "proposal": proposal,
        }
        translation = {
            "language": language,
            "wording": wording,
            "role": "gloss" if profile == "gloss_only" else "title",
            "signoff": signoff,
        }
        other_wording = profile == "unmatched_signoff" and rng.choice((True, False))
        rights = {
            "language": other_language
            if profile == "unmatched_signoff" and not other_wording
            else language,
            "authorized_title": alternate if other_wording else wording,
            "state": "awaiting signature" if profile == "unsigned" else "signed",
        }
        yield (
            label,
            (
                label_copy,
                translation,
                rights,
                accession,
                {"original_title": original, "language": "English"},
            ),
        )


_LABELS = dict(_records())
_PROPOSALS = {label["proposal"]: proposal for label, proposal, *_ in _LABELS.values()}
_SIGNOFFS = {
    proposal["signoff"]: rights for _, proposal, rights, _, _ in _LABELS.values()
}
_ACCESSIONS = {accession: card for _, _, _, accession, card in _LABELS.values()}


def _label(label):
    return _LABELS[label][0]


def _proposal(proposal):
    return _PROPOSALS[proposal]


def _rights(signoff):
    return _SIGNOFFS[signoff]


def _accession(accession):
    return _ACCESSIONS[accession]


def _outcome(label, proposal, rights):
    if proposal["role"] != "title":
        return "gloss_only"
    if label["language"] != proposal["language"]:
        return "wrong_locale"
    if rights["state"] != "signed":
        return "unsigned"
    if (rights["language"], rights["authorized_title"]) != (
        proposal["language"],
        proposal["wording"],
    ):
        return "unmatched_signoff"
    if label["display_title"] == proposal["wording"]:
        return "unchanged"
    return "ready"


def _apply(label, signoff):
    copy = _label(label)
    proposal = _proposal(copy["proposal"])
    if (
        signoff != proposal["signoff"]
        or _outcome(copy, proposal, _rights(signoff)) != "ready"
    ):
        return {"status": "refused"}
    return {"status": "display title changed"}


def _cases(rng, count, *, branch=None):
    eligible = [
        {
            "label": key,
            "proposal": label["proposal"],
            "signoff": proposal["signoff"],
            "accession": accession,
        }
        for key, (label, proposal, rights, accession, _) in _LABELS.items()
        if branch is None or _outcome(label, proposal, rights) == branch
    ]
    return rng.sample(eligible, count)


LABEL = Parameter(("label", "label_draft"))
PROPOSAL = Parameter(("proposal", "translation_entry"))
SIGNOFF = Parameter(("signoff", "rights_record"))
ACCESSION = Parameter(("accession", "catalog_card"))
LABEL_CALL = Call("label", label="{label}", save_as="copy")
REVIEW = User(
    (
        "On {label}, use the linked translation as the display title only if it's marked as a title in the label's language and its signoff approves those exact words in that language. Leave the gloss alone.",
        "Update the title on {label} if its linked wording is a title rather than a gloss, matches the label language, and has a signed authorization for that exact title and language. Don't rewrite explanatory text.",
        "Change {label}'s display title only to a linked title translation in the right language with matching signed wording. Don't promote a gloss or edit any explanation.",
    )
)
_REPLIES = {
    "gloss_only": "No change. “{candidate.wording}” is tagged as an explanatory gloss, not a title.",
    "wrong_locale": "No change. The draft is in {copy.language}; the proposed title is in {candidate.language}.",
    "unsigned": "No change. The title authorization is still {approval.state}.",
    "unmatched_signoff": "No change. The signoff lists “{approval.authorized_title}” for {approval.language}; it doesn't authorize the proposal “{candidate.wording}” for {candidate.language}.",
    "unchanged": "No change needed. The label already uses “{copy.display_title}”, the authorized title.",
    "ready": "Changed the {copy.language} display title to “{candidate.wording}”. The gloss was left alone.",
}


def _review(branch):
    steps = (
        REVIEW,
        LABEL_CALL,
        Call("proposal", proposal="{copy.proposal}", save_as="candidate"),
    )
    if branch not in ("gloss_only", "wrong_locale"):
        steps += (Call("rights", signoff="{candidate.signoff}", save_as="approval"),)
    if branch == "ready":
        steps += (Call("apply", label="{label}", signoff="{candidate.signoff}"),)
    return (*steps, Assistant((_REPLIES[branch],)))


SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("label", _label),
        ("proposal", _proposal),
        ("rights", _rights),
        ("accession", _accession),
        ("apply", _apply),
    )
}
SCHEMA = Schema(
    id="public_art_tour_title_translation_role",
    offer_all_tools=True,
    tools=(
        Tool(
            "label",
            ("read_title_on_label", "tour_label_title"),
            (
                "Read label language, displayed title and linked proposal.",
                "Inspect the working copy's current title and translation link.",
            ),
            (LABEL,),
        ),
        Tool(
            "proposal",
            ("read_translation_proposal", "translation_role"),
            (
                "Read proposed wording, language, role and approval link.",
                "Check whether a translation entry is a title or a gloss.",
            ),
            (PROPOSAL,),
        ),
        Tool(
            "rights",
            ("read_title_signoff", "title_authorization"),
            (
                "Read signature state, title wording and language approved.",
                "Retrieve the rights desk's exact title authorization.",
            ),
            (SIGNOFF,),
        ),
        Tool(
            "accession",
            ("read_original_work_title", "accession_title"),
            (
                "Read the original catalog title and its language.",
                "Retrieve the work's accession title, not a tour translation.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "apply",
            ("apply_authorized_title", "set_label_title_from_signoff"),
            (
                "Apply exact signed title wording to the named label only.",
                "Replace a display title from an eligible approval; leave the gloss untouched.",
            ),
            (LABEL, SIGNOFF),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_review(branch),), partial(_cases, branch=branch))
            for branch in _PROFILES
        ),
        Task(
            "read_display_title",
            (
                (
                    User(
                        (
                            "What title is actually displayed in draft label {label}? Include the label language.",
                            "Read the present display title on {label}, not what the translator proposed.",
                            "For {label}, what's written in the title field and which language edition is it?",
                        )
                    ),
                    LABEL_CALL,
                    Assistant(
                        (
                            "{copy.language} label; displayed title: “{copy.display_title}”.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_proposed_role",
            (
                (
                    User(
                        (
                            "Is translation entry {proposal} a title or a gloss? Give me the wording it proposes.",
                            "What wording, language and intended role are recorded on proposal {proposal}?",
                            "Look at {proposal} and tell me what its translation is for, without changing the label.",
                        )
                    ),
                    Call("proposal", proposal="{proposal}"),
                    Assistant(
                        ("{result.language} {result.role}: “{result.wording}”.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_signed_wording",
            (
                (
                    User(
                        (
                            "Which title and language are on rights record {signoff}, and has it been signed?",
                            "Read the authorization for {signoff}. I need the exact wording and signature state, not the proposal.",
                            "Find the title entered in signoff {signoff}, its language and whether authorization is signed.",
                        )
                    ),
                    Call("rights", signoff="{signoff}"),
                    Assistant(
                        (
                            "{result.language} title on record: “{result.authorized_title}”. Signoff: {result.state}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_original_title",
            (
                (
                    User(
                        (
                            "Give me the original title on accession card {accession}, not an explanatory translation.",
                            "What's the cataloged title and source language on {accession}?",
                            "Read {accession} for the artist's original work title; don't look at the tour label.",
                        )
                    ),
                    Call("accession", accession="{accession}"),
                    Assistant(
                        (
                            "Original title: “{result.original_title}” ({result.language}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
