"""Keep temporary consist captions separate from registered model titles."""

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


def _build():
    rng = Random(83097)
    refs = iter(
        f"{n:07x}" for n in rng.sample(range(0x1000000, 0x10000000), 220 * 5 * 6)
    )
    labels, approvals, models, consists, by_label, by_approval = {}, {}, {}, {}, {}, {}
    pools = {
        key: [] for key in ("ready", "group", "unsigned", "wrong_model", "wrong_title")
    }
    titles = (
        "Alder Railcar",
        "Marsh Tank Engine",
        "Quarry Brake Van",
        "Harbor Coach",
        "Pine Switcher",
    )
    names = (
        "Market Day Local",
        "Coastal Goods",
        "School Excursion",
        "Night Mail",
        "Valley Shuttle",
    )
    for outcome, pool in pools.items():
        for _ in range(220):
            exhibit, label, model, neighbor, proof, other = (
                next(refs) for _ in range(6)
            )
            current, proposed, alternate = rng.sample(titles, 3)
            group, replacement = rng.sample(names, 2)
            scope = "consist" if outcome == "group" else "model"
            labels[exhibit] = {"label": label, "scope": scope, "model": model}
            approvals[exhibit] = {
                "approval": proof,
                "status": "draft" if outcome == "unsigned" else "signed",
                "model": other if outcome == "wrong_model" else model,
                "title": alternate if outcome == "wrong_title" else proposed,
            }
            models[exhibit] = {"model": model, "title": current}
            consists[exhibit] = {
                "label": neighbor if scope == "model" else label,
                "caption": group,
                "next_caption": replacement,
            }
            by_label[label] = labels[exhibit]
            by_approval[proof] = approvals[exhibit]
            pool.append({"exhibit": exhibit, "title": proposed})
    return labels, approvals, models, consists, by_label, by_approval, pools


LABELS, APPROVALS, MODELS, CONSISTS, BY_LABEL, BY_APPROVAL, POOLS = _build()
ALL = tuple(case for pool in POOLS.values() for case in pool)


def _label(exhibit):
    return LABELS[exhibit]


def _approval(exhibit):
    return APPROVALS[exhibit]


def _model(exhibit):
    return MODELS[exhibit]


def _consist(exhibit):
    return CONSISTS[exhibit]


def _replace(label, approval, title):
    selection, signoff = BY_LABEL[label], BY_APPROVAL[approval]
    if (
        selection["scope"] != "model"
        or signoff["status"] != "signed"
        or selection["model"] != signoff["model"]
        or title != signoff["title"]
    ):
        return {"changed": False}
    return {"title": title}


def _cases(rng, count, *, outcome=None):
    return rng.sample(ALL if outcome is None else POOLS[outcome], count)


def _task(key, request, calls, reply, outcome=None):
    return Task(
        key, ((request, *calls, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


EXHIBIT = Parameter(("exhibit", "display_ref"))
LABEL = Call("label", exhibit="{exhibit}", save_as="placement")
APPROVAL = Call("approval", exhibit="{exhibit}", save_as="signoff")
MODEL = Call("model", exhibit="{exhibit}")
CONSIST = Call("consist", exhibit="{exhibit}")
REPLACE = Call(
    "replace", label="{placement.label}", approval="{signoff.approval}", title="{title}"
)
CHANGE = User(
    (
        'At {exhibit}, replace the selected label with "{title}" only if it labels a model and signed approval matches that model and text.',
        'Use "{title}" on the chosen label at {exhibit} only with a model label and signed approval for the same model and title.',
        'Please change the selected label at {exhibit} to "{title}" if it is model-specific and that exact title is signed off for its model.',
    )
)

SCHEMA = Schema(
    "toy_train_exhibit_consist_label_scope",
    (
        Tool(
            "label",
            ("inspect_label_mount", "read_selected_label"),
            (
                "Identify the selected label's scope and associated model.",
                "Read whether the selected card labels a consist or a model.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "approval",
            ("read_title_approval", "find_copy_signoff"),
            (
                "Read the independent proof for proposed model copy.",
                "Get the model title approval and signature status.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "model",
            ("read_model_register", "get_catalog_title"),
            (
                "Read the registered individual model title.",
                "Get the catalog name, not the consist caption.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "consist",
            ("read_consist_caption", "get_group_sign"),
            (
                "Read the temporary train grouping's signs.",
                "Get the current and planned consist captions.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "replace",
            ("replace_model_label", "apply_model_copy"),
            (
                "Replace only model-scoped display copy under signed approval.",
                "Install approved model text on a selected label.",
            ),
            (
                Parameter(("label", "card_ref")),
                Parameter(("approval", "proof_ref")),
                Parameter(("title", "new_text")),
            ),
        ),
    ),
    (
        _task(
            "registered_title",
            User(
                (
                    "What title identifies the individual model at {exhibit} in the catalog?",
                    "At {exhibit}, give me the model's registered name, not the grouping.",
                    "What name is filed for the model shown at {exhibit}?",
                )
            ),
            (MODEL,),
            'The model is registered as "{result.title}".',
        ),
        _task(
            "temporary_caption",
            User(
                (
                    "What does the temporary consist sign at {exhibit} say now?",
                    "Read the current caption for the whole train at {exhibit}.",
                    "At {exhibit}, what name is the displayed grouping using today?",
                )
            ),
            (CONSIST,),
            'The current consist caption is "{result.caption}".',
        ),
        _task(
            "selected_scope",
            User(
                (
                    "Does the selected card at {exhibit} describe the model or the full train?",
                    "Tell me what the chosen label at {exhibit} applies to; don't change it.",
                    "Which level is the selected card at {exhibit} written for?",
                )
            ),
            (LABEL,),
            "The selected card is scoped to the {placement.scope}; I left it unchanged.",
        ),
        _task(
            "change_approved",
            CHANGE,
            (LABEL, APPROVAL, REPLACE),
            'I replaced the model label with "{result.title}".',
            "ready",
        ),
        _task(
            "hold_consist",
            CHANGE,
            (LABEL, APPROVAL),
            "No change: the selected card labels the temporary consist.",
            "group",
        ),
        _task(
            "hold_unsigned",
            CHANGE,
            (LABEL, APPROVAL),
            "No change: the title approval is still a draft.",
            "unsigned",
        ),
        _task(
            "hold_other_model",
            CHANGE,
            (LABEL, APPROVAL),
            "No change: signed approval is for a different model.",
            "wrong_model",
        ),
        _task(
            "hold_other_copy",
            CHANGE,
            (LABEL, APPROVAL),
            'No change: the approval is for "{signoff.title}", not "{title}".',
            "wrong_title",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("label", _label),
        ("approval", _approval),
        ("model", _model),
        ("consist", _consist),
        ("replace", _replace),
    )
}
