"""Keep a shop's quote, customer signoff, and technician draft separate."""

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


WORK = (
    ("replace washer", "descale valve", "replace handle"),
    ("reseat door hinge", "replace gasket", "realign latch"),
    ("replace caster", "refinish frame", "tighten shelf"),
    ("patch torn seam", "replace zipper", "shorten strap"),
    ("adjust brake cable", "replace grips", "true rear wheel"),
    ("replace lamp socket", "polish base", "change shade"),
)


def _cases(rng, count):
    for _ in range(count):
        base, option, other = rng.choice(WORK)
        signature = rng.choice(
            (
                f"signed: {base}",
                f"signed: {option}",
                f"signed: {base} + {option}",
                f"verbal: {base}",
                f"signed: {other}",
                "not returned",
            )
        )
        yield {
            "job": f"R{rng.randrange(10000, 99999)}",
            "base": base,
            "option": option,
            "quote": f"base: {base} / optional: {option}",
            "signature": signature,
            "signed_scope": rng.choice((base, option)),
            "draft_scope": rng.choice((base, option, other)),
        }


def _split_quote(quote):
    base, option = quote.split(" / ")
    return {
        "base": base.removeprefix("base: "),
        "option": option.removeprefix("optional: "),
    }


def _read_signoff(signature):
    return {
        "written_scope": signature.removeprefix("signed: ")
        if signature.startswith("signed: ")
        else "none"
    }


def _match_scope(base, option, signature):
    signed = _read_signoff(signature)["written_scope"]
    if set(signed.split(" + ")) == {base, option}:
        return {"kind": "technician", "body": f"Do only: {base} and {option}."}
    if signed in (base, option):
        excluded = option if signed == base else base
        return {
            "kind": "technician",
            "body": f"Do only: {signed}. Leave out: {excluded}.",
        }
    return {
        "kind": "clarification",
        "body": f"Which quoted work do you approve in writing: {base}, {option}, or both?",
    }


def _stage_draft(job, kind, body):
    receipt = blake2s(f"{job}:{kind}:{body}".encode(), digest_size=4).hexdigest()
    return {"job": job, "draft": kind, "receipt": receipt, "status": "staged, not sent"}


def _check_copy(signed_scope, draft_scope):
    return {
        "finding": "matches signoff"
        if signed_scope == draft_scope
        else "differs from signoff"
    }


JOB = Parameter(("job", "repair_ref"))
QUOTE = Parameter(("quote", "estimate_text"))
BASE = Parameter(("base", "standard_line"))
OPTION = Parameter(("option", "add_on"))
SIGNATURE = Parameter(("signature", "customer_slip"))
TOOLS = (
    Tool(
        "quote",
        ("split_quote", "read_estimate_lines"),
        (
            "Separate base and optional estimate lines.",
            "Parse quoted scope, not approval.",
        ),
        (QUOTE,),
    ),
    Tool(
        "signoff",
        ("read_signoff", "inspect_approval"),
        (
            "Extract written approval from a customer slip.",
            "Identify signed scope, ignoring verbal assent.",
        ),
        (SIGNATURE,),
    ),
    Tool(
        "match",
        ("match_scope", "resolve_work_scope"),
        (
            "Compare quoted lines with written approval; propose a draft.",
            "Determine technician or clarification wording from quote and signoff.",
        ),
        (BASE, OPTION, SIGNATURE),
    ),
    Tool(
        "stage",
        ("stage_repair_draft", "save_shop_draft"),
        (
            "Stage an unsent technician or clarification draft.",
            "Save draft wording without dispatching work.",
        ),
        (JOB, Parameter(("kind", "draft_type")), Parameter(("body", "draft_text"))),
    ),
    Tool(
        "copy",
        ("check_handoff_copy", "audit_dispatch_scope"),
        (
            "Compare a technician copy with independently supplied signed scope.",
            "Flag any difference between dispatch wording and signoff.",
        ),
        (
            Parameter(("signed_scope", "approved_line")),
            Parameter(("draft_scope", "dispatch_line")),
        ),
    ),
)

SCHEMA = Schema(
    "repair_estimate_scope_handoff",
    TOOLS,
    (
        Task(
            "stage_from_documents",
            (
                (
                    User(
                        (
                            "For {job}, estimate: {quote}; customer slip: {signature}. Stage a technician draft for signed work only, or a clarification draft if nothing matches. Don't send it.",
                            "Leave an unsent draft on {job}. Use {quote} and the slip ({signature}): technician instructions only for matching written approval, otherwise ask the customer.",
                            "Prep {job} from this estimate ({quote}) and signoff ({signature}). Stage either a signed-scope-only handoff or a clarification if no quoted line was signed. No dispatch.",
                        )
                    ),
                    Call("quote", quote="{quote}", save_as="estimate"),
                    Call(
                        "match",
                        base="{estimate.base}",
                        option="{estimate.option}",
                        signature="{signature}",
                        save_as="plan",
                    ),
                    Call("stage", job="{job}", kind="{plan.kind}", body="{plan.body}"),
                    Assistant(
                        ("{result.draft} draft {result.status} for {job}: {plan.body}",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_quote_only",
            (
                (
                    User(
                        (
                            "Break down this estimate: {quote}. Which line is optional?",
                            "Show what's base and what's extra in {quote}.",
                            "Read the quote, not the approval: {quote}. What is the add-on?",
                        )
                    ),
                    Call("quote", quote="{quote}"),
                    Assistant(
                        (
                            "Base: {result.base}. Optional: {result.option}. The quote isn't authorization.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_signature_only",
            (
                (
                    User(
                        (
                            "Does this slip give written approval? {signature}. Just check; don't start work.",
                            "Tell me what, if anything, the customer signed on this slip: {signature}. No handoff yet.",
                            "Before anyone starts, check this signoff: {signature}. I'm not authorizing a draft or any work.",
                        )
                    ),
                    Call("signoff", signature="{signature}"),
                    Assistant(
                        (
                            "Written scope: {result.written_scope}. No draft or work started.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_scope",
            (
                (
                    User(
                        (
                            "Base is {base}; option is {option}; slip says {signature}. What could go in a handoff? Don't save one.",
                            "Compare {base} (base) and {option} (extra) against {signature}; give me proposed wording only.",
                            "With {base} quoted as base, {option} as an add-on and slip {signature}, preview the next note, but don't stage it.",
                        )
                    ),
                    Call(
                        "match",
                        base="{base}",
                        option="{option}",
                        signature="{signature}",
                    ),
                    Assistant(
                        (
                            "Suggested {result.kind} wording: {result.body} Nothing staged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_dispatch_copy",
            (
                (
                    User(
                        (
                            "Signed scope reads '{signed_scope}'; the technician copy reads '{draft_scope}'. Do they match? Don't edit.",
                            "Check dispatch copy '{draft_scope}' against signed work '{signed_scope}'. Just report.",
                            "Compare the two records: technician copy '{draft_scope}', signed scope '{signed_scope}'. Are they the same?",
                        )
                    ),
                    Call(
                        "copy",
                        signed_scope="{signed_scope}",
                        draft_scope="{draft_scope}",
                    ),
                    Assistant(
                        ("The technician copy {result.finding}. I didn't edit it.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "quote": (direct_case, _split_quote),
    "signoff": (direct_case, _read_signoff),
    "match": (direct_case, _match_scope),
    "stage": (direct_case, _stage_draft),
    "copy": (direct_case, _check_copy),
}
