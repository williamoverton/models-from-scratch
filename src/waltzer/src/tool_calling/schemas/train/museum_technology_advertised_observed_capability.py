"""Compare museum advertising with model documentation and scoped inspection."""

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

EXHIBIT_LINES = (
    (
        "Linden slide viewer",
        ("original carrier", "wide carrier"),
        (
            ("accepts glass slides", "Glass mounts welcome!"),
            ("accepts card slides", "Card mounts welcome!"),
        ),
    ),
    (
        "Fable label reader",
        ("standard tray", "wide tray"),
        (
            ("accepts wide labels", "Wide labels welcome!"),
            ("accepts round labels", "Reads round labels too!"),
        ),
    ),
    (
        "Moor ticket printer",
        ("standard feed", "roll feed"),
        (
            ("prints two colors", "Two colors on every ticket!"),
            ("prints serial numbers", "Numbers on every ticket!"),
        ),
    ),
    (
        "Sparrow card index",
        ("counter cabinet", "desk cabinet"),
        (
            ("holds oversize cards", "Room for the largest cards!"),
            ("holds dividers", "Room for every divider!"),
        ),
    ),
    (
        "Clover page counter",
        ("standard cradle", "tilted cradle"),
        (
            ("counts bound pages", "Even counts bound pages!"),
            ("counts stiff pages", "Stiff pages count, too!"),
        ),
    ),
)

SCOPE_CASES = (
    "matching",
    "manual model",
    "manual claim",
    "inspection object",
    "inspection claim",
    "inspection setup",
)


def _fixtures():
    rng = Random(281403)
    refs = iter(rng.sample(range(10000, 99000), 4800))
    exhibits, ads, manuals, reports = {}, {}, {}, {}
    objects_by_model, pending_objects = {}, []
    for _ in range(1200):
        obj, ad, doc, report = (f"MC{next(refs)}" for _ in range(4))
        family, configurations, claims = rng.choice(EXHIBIT_LINES)
        (claim, quote), (other_claim, _) = rng.sample(claims, 2)
        condition, other_condition = rng.sample(configurations, 2)
        variant, sibling = rng.sample(("II", "III", "IV"), 2)
        model = f"{family} {variant}"
        scope = rng.choice(SCOPE_CASES)
        exhibits[obj] = {"model": model, "ad": ad, "manual": doc, "report": report}
        objects_by_model.setdefault(model, []).append(obj)
        ads[ad] = {"quote": quote, "claim": claim, "condition": condition}
        manuals[doc] = {
            "model": f"{family} {sibling}" if scope == "manual model" else model,
            "claim": other_claim if scope == "manual claim" else claim,
            "finding": rng.choice(("lists", "rules out", "does not address")),
        }
        reports[report] = {
            "object": obj,
            "claim": other_claim if scope == "inspection claim" else claim,
            "condition": other_condition if scope == "inspection setup" else condition,
            "finding": rng.choice(("observed", "ruled out", "not assessed")),
        }
        if scope == "inspection object":
            pending_objects.append((report, model))
    for report, model in pending_objects:
        original = reports[report]["object"]
        peers = [obj for obj in objects_by_model[model] if obj != original]
        if peers:
            reports[report]["object"] = rng.choice(peers)
    return exhibits, ads, manuals, reports


EXHIBITS, ADS, MANUALS, REPORTS = _fixtures()


def _cases(rng, count):
    for obj in rng.sample(tuple(EXHIBITS), count):
        yield {"obj": obj, **EXHIBITS[obj]}


def _identity(obj):
    return EXHIBITS[obj]


def _ad(ad):
    return ADS[ad]


def _manual(doc):
    return MANUALS[doc]


def _inspection(report):
    return REPORTS[report]


def _compare(obj, ad, doc, report):
    model = EXHIBITS[obj]["model"]
    advert, manual, inspection = ADS[ad], MANUALS[doc], REPORTS[report]
    claim = advert["claim"]
    if manual["model"] != model:
        doc_signal, doc_note = 0, f"Manual covers {manual['model']}, not this model."
    elif manual["claim"] != claim:
        doc_signal, doc_note = (
            0,
            f"The exact-model manual covers '{manual['claim']}', not this claim.",
        )
    else:
        finding = manual["finding"]
        doc_signal = {"lists": 1, "rules out": -1, "does not address": 0}[finding]
        doc_note = f"Exact-model manual {finding} the capability."
    if inspection["object"] != obj:
        obs_signal, obs_note = (
            0,
            f"The inspection is for {inspection['object']}, a different object.",
        )
    elif inspection["claim"] != claim:
        obs_signal, obs_note = (
            0,
            f"The inspection covers '{inspection['claim']}', not this claim.",
        )
    elif inspection["condition"] != advert["condition"]:
        obs_signal, obs_note = (
            0,
            f"Inspection covered {inspection['condition']}, not {advert['condition']}.",
        )
    else:
        finding = inspection["finding"]
        obs_signal = {"observed": 1, "ruled out": -1, "not assessed": 0}[finding]
        obs_note = f"Matching inspection: {finding}."
    signals = {doc_signal, obs_signal}
    if {-1, 1} <= signals:
        verdict = "Disputed"
    elif -1 in signals:
        verdict = "Contradicted"
    elif obs_signal == 1:
        verdict = "Observed under the stated condition"
    else:
        verdict = "Unverified in inspection"
    return {"verdict": verdict, "documentation": doc_note, "inspection": obs_note}


def _task(task_id, prompts, *calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "museum_technology_advertised_observed_capability",
    (
        Tool(
            "identity",
            ("read_exhibit_identification", "artifact_model_links"),
            (
                "Read the exhibit's exact model and evidence links.",
                "Identify the cataloged model and related sources.",
            ),
            (Parameter(("obj", "artifact_ref")),),
        ),
        Tool(
            "ad",
            ("read_period_ad", "advertising_quote"),
            (
                "Read an advertisement's quote and claim scope.",
                "Find the quoted promise and its stated configuration.",
            ),
            (Parameter(("ad", "ad_ref")),),
        ),
        Tool(
            "manual",
            ("read_manual_excerpt", "documented_capability"),
            (
                "Read which model and capability a manual covers.",
                "Get the historical manual entry, with model variant.",
            ),
            (Parameter(("doc", "manual_ref")),),
        ),
        Tool(
            "inspection",
            ("read_exhibit_inspection", "observed_capability"),
            (
                "Read what an inspection observed and under what conditions.",
                "Get the inspection finding and its scope.",
            ),
            (Parameter(("report", "inspection_ref")),),
        ),
        Tool(
            "compare",
            ("check_advertised_capability", "compare_capability_sources"),
            (
                "Check an advert against model and inspection evidence.",
                "Compare a quoted claim with scoped manual and inspection records.",
            ),
            (
                Parameter(("obj", "artifact_ref")),
                Parameter(("ad", "ad_ref")),
                Parameter(("doc", "manual_ref")),
                Parameter(("report", "inspection_ref")),
            ),
        ),
    ),
    (
        _task(
            "quote",
            (
                "Quote ad {ad} verbatim for {obj}. Don't turn its copy into a verified observation.",
                "What wording did period ad {ad} use, and for which configuration?",
                "Read {ad} just for its original promotional wording and the stated setup.",
            ),
            Call("ad", ad="{ad}"),
            reply='The ad says "{result.quote}" for {result.condition}.',
        ),
        _task(
            "documentation",
            (
                "Read manual excerpt {manual} for {obj}. Which model and capability does the excerpt cover?",
                "For source {manual}, give the model and what the manual says, not what was seen at inspection.",
                "I need only the model and capability finding in manual entry {manual}.",
            ),
            Call("manual", doc="{manual}"),
            reply="For {result.model}, capability '{result.claim}': the manual {result.finding} it.",
        ),
        _task(
            "inspection",
            (
                "Read inspection {report} for {obj}. What did it establish, and in what configuration?",
                "What was seen in {report}, if anything? Keep the configuration with the finding.",
                "Give me inspection {report}'s capability finding and scope, without using ad or manual text.",
            ),
            Call("inspection", report="{report}"),
            reply="Report subject: {result.object}. Capability '{result.claim}': {result.finding} ({result.condition}).",
        ),
        _task(
            "identify_model",
            (
                "What exact model is cataloged under exhibit {obj}? I don't need a capability decision.",
                "Read {obj}'s identification record and give me its model variant.",
                "Which model name and suffix are recorded for {obj}, not merely the family name?",
            ),
            Call("identity", obj="{obj}"),
            reply="The exhibit is cataloged as {result.model}.",
        ),
        _task(
            "verify_claim",
            (
                "Fact-check the linked period ad for {obj} using the manual and inspection. Keep unsupported and contradicted claims distinct.",
                "For {obj}, quote the linked ad, then compare it with the linked manual and inspection in scope.",
                "Can the gallery present the linked claim for {obj} as observed? Quote it and check the model and inspection context.",
            ),
            Call("identity", save_as="identity", obj="{obj}"),
            Call("ad", save_as="advert", ad="{identity.ad}"),
            Call(
                "compare",
                obj="{obj}",
                ad="{identity.ad}",
                doc="{identity.manual}",
                report="{identity.report}",
            ),
            reply='Ad: "{advert.quote}" Status: {result.verdict}. {result.documentation} {result.inspection}',
        ),
        _task(
            "hold_capability_edit",
            (
                "Someone wants {obj}'s observed-capability field changed from ad {ad} alone. Read the ad; no edit.",
                "Check period ad {ad} for {obj}. No inspection is supplied and I'm not approving a label change.",
                "I have only ad {ad} to support a new claim for {obj}. Read it, but leave observed capability alone.",
            ),
            Call("ad", ad="{ad}"),
            reply='The ad says "{result.quote}" but that alone is not an observation. No change made.',
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "identity": (direct_case, _identity),
    "ad": (direct_case, _ad),
    "manual": (direct_case, _manual),
    "inspection": (direct_case, _inspection),
    "compare": (direct_case, _compare),
}
