"""Trace bibliographic see-links and require a uniquely attested cycle member."""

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


_TITLES = (
    "Lemon Tarts",
    "Pear Pies",
    "Oat Cakes",
    "Quince Jelly",
    "Apple Pasties",
    "Rice Pudding",
    "Almond Wafers",
    "Plum Cakes",
    "Orange Custard",
    "Sponge Cakes",
)


def _walk(start, edges):
    trail = []
    while start not in trail:
        trail.append(start)
        start = edges[start]
    return trail, trail[trail.index(start) :]


def _eligible(signed, members):
    return tuple(heading for heading in signed if heading in members)


def _fixtures():
    rng = Random(20651)
    slips, ledgers, registry = {}, {}, {}
    for keys in zip(*(rng.sample(range(0x100000), 2800) for _ in range(3))):
        slip, ledger, receipt = (f"{key:05x}" for key in keys)
        size = rng.choice((2, 3))
        *members, lead, outside = rng.sample(_TITLES, size + 2)
        edges = dict(zip(members, members[1:] + members[:1]))
        start = members[0]
        if rng.random() < 0.4:
            edges[lead] = start
            start = lead
        supported = rng.choices((0, 1, 2), (2, 5, 3))[0]
        signed = rng.sample(members, supported)
        if rng.random() < 0.5:
            signed.append(rng.choice((lead, outside)))
        rng.shuffle(signed)
        unsigned = rng.choice(
            [heading for heading in members if heading not in signed] or [outside]
        )
        slips[slip] = {
            "start": start,
            "edges": edges,
            "ledger": ledger,
            "receipt": receipt,
        }
        ledgers[ledger] = {"signed": tuple(signed), "unsigned": unsigned}
        allowed = _eligible(signed, members)
        if len(allowed) == 1:
            observed = (
                allowed[0]
                if rng.random() < 0.72
                else rng.choice(
                    [
                        heading
                        for heading in (*members, outside)
                        if heading != allowed[0]
                    ]
                )
            )
            registry[receipt] = {"heading": observed}
    return slips, ledgers, registry


_SLIPS, _LEDGERS, _REGISTER = _fixtures()


def _read_edge(slip):
    row = _SLIPS[slip]
    start = row["start"]
    return {"from": start, "see": row["edges"][start]}


def _trace_cycle(slip):
    row = _SLIPS[slip]
    trail, members = _walk(row["start"], row["edges"])
    return {
        "path": " → ".join((*trail, members[0])),
        "members": "; ".join(members),
        "ledger": row["ledger"],
    }


def _read_attestations(ledger, members):
    witness = _LEDGERS[ledger]
    eligible = _eligible(witness["signed"], members.split("; "))
    result = {
        "signed": "; ".join(witness["signed"]) or "none",
        "unsigned": witness["unsigned"],
        "eligible": "; ".join(eligible) or "none",
    }
    if len(eligible) == 1:
        result["canonical"] = eligible[0]
    return result


def _record_resolution(slip, heading):
    row = _SLIPS[slip]
    _, members = _walk(row["start"], row["edges"])
    if _eligible(_LEDGERS[row["ledger"]]["signed"], members) != (heading,):
        raise ValueError("Canonical heading must be the only signed cycle member")
    return {"receipt": row["receipt"]}


def _read_resolution(receipt):
    return _REGISTER[receipt]


def _cases(rng, count, intent):
    candidates = []
    for slip, row in _SLIPS.items():
        ledger, receipt = row["ledger"], row["receipt"]
        _, members = _walk(row["start"], row["edges"])
        signed = _eligible(_LEDGERS[ledger]["signed"], members)
        observed = _REGISTER.get(receipt)
        if intent in ("edge", "trace", "ledger") or (intent == "register" and observed):
            candidates.append(
                {
                    "slip": slip,
                    "ledger": ledger,
                    "member_list": "; ".join(members),
                    "receipt": receipt,
                }
            )
            continue
        if not signed:
            outcome = "no-witness"
        elif len(signed) > 1:
            outcome = "competing-witnesses"
        elif observed["heading"] == signed[0]:
            outcome = "verified"
        else:
            outcome = "mismatch"
        if intent == outcome:
            candidates.append({"slip": slip})
    yield from rng.sample(candidates, count)


_REQUEST = User(
    (
        "Trace the see-links from {slip}. Record a canonical heading only if exactly one cycle member has a signed heading attestation. Verify the register; don't edit source links.",
        "Follow {slip} into its loop. File a resolution only for the sole signed-attested member of the loop, then read it back. Leave the original see-lines alone.",
        "Resolve {slip} only if one and only one heading in the cycle is attested by a signed record. Check any filed resolution; keep the original references.",
    )
)
_TRACE = Call("trace", slip="{slip}", save_as="loop")
_ATTEST = Call(
    "ledger", ledger="{loop.ledger}", members="{loop.members}", save_as="witness"
)
_FILE = Call("record", slip="{slip}", heading="{witness.canonical}", save_as="filing")
_CHECK = Call("register", receipt="{filing.receipt}", save_as="stored")
_SLIP = Parameter(("slip", "starting_reference"))
_LEDGER = Parameter(("ledger", "attestation_file"))
_MEMBERS = Parameter(("members", "cycle_headings"))
_RECEIPT = Parameter(("receipt", "resolution_ticket"))

SCHEMA = Schema(
    "recipe_title_index_see_reference_cycle_resolution",
    (
        Tool(
            "edge",
            ("read_see_line", "inspect_reference_slip"),
            (
                "Read one see-link without following its target.",
                "Return the source and immediate target on a slip.",
            ),
            (_SLIP,),
        ),
        Tool(
            "trace",
            ("trace_see_chain", "follow_title_references"),
            (
                "Follow see-links to the repeat; return the cycle members and ledger key.",
                "Trace the chain and distinguish the loop from its lead-in.",
            ),
            (_SLIP,),
        ),
        Tool(
            "ledger",
            ("read_heading_attestations", "check_signed_cycle_witnesses"),
            (
                "Read title attestations and restrict signed support to the given members.",
                "Find signed evidence within the supplied list of cycle headings.",
            ),
            (_LEDGER, _MEMBERS),
        ),
        Tool(
            "record",
            ("file_cycle_resolution", "save_canonical_heading"),
            (
                "Record a supported canonical heading without changing source links.",
                "File the uniquely signed cycle heading and return a receipt.",
            ),
            (_SLIP, Parameter(("heading", "canonical_title"))),
        ),
        Tool(
            "register",
            ("read_cycle_register", "inspect_canonical_filing"),
            (
                "Read the actual canonical heading by resolution receipt.",
                "Look up the observed resolution without touching see-lines.",
            ),
            (_RECEIPT,),
        ),
    ),
    (
        Task(
            "one-reference",
            (
                (
                    User(
                        (
                            "Read the see-line on slip {slip}, but don't follow the target.",
                            "What's the first jump from {slip}? I only want the recorded link.",
                            "Quote one reference from {slip}; stop after its immediate destination.",
                        )
                    ),
                    Call("edge", slip="{slip}"),
                    Assistant(("{result.from} — see {result.see}.",)),
                ),
            ),
            partial(_cases, intent="edge"),
        ),
        Task(
            "trace-only",
            (
                (
                    User(
                        (
                            "Follow the chain from {slip} through its first repeat. Don't resolve it.",
                            "Show me the path and loop members from {slip}. No canonical selection.",
                            "Trace references starting at {slip}; distinguish any lead-in from the actual cycle.",
                        )
                    ),
                    _TRACE,
                    Assistant(("Path: {loop.path}. Members: {loop.members}.",)),
                ),
            ),
            partial(_cases, intent="trace"),
        ),
        Task(
            "attestation-only",
            (
                (
                    User(
                        (
                            "In ledger {ledger}, which of these cycle members have signed support: {member_list}? No filing.",
                            "Limit signed heading evidence in {ledger} to {member_list}. Just report the matches.",
                            "Check signed attestations under {ledger} for the members {member_list}; don't record a resolution.",
                        )
                    ),
                    Call("ledger", ledger="{ledger}", members="{member_list}"),
                    Assistant(("Signed cycle headings: {result.eligible}.",)),
                ),
            ),
            partial(_cases, intent="ledger"),
        ),
        Task(
            "read-stored-resolution",
            (
                (
                    User(
                        (
                            "Which canonical heading was stored under {receipt}?",
                            "Read the resolution register for {receipt}; just quote the filed heading.",
                            "What's the actual canonical title on receipt {receipt}? No changes.",
                        )
                    ),
                    Call("register", receipt="{receipt}"),
                    Assistant(("Filed heading: “{result.heading}”.",)),
                ),
            ),
            partial(_cases, intent="register"),
        ),
        Task(
            "no-signed-member",
            (
                (
                    _REQUEST,
                    _TRACE,
                    _ATTEST,
                    Assistant(
                        (
                            "{loop.path}. No member has a signed attestation. The cycle remains unresolved; nothing filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="no-witness"),
        ),
        Task(
            "competing-signed-members",
            (
                (
                    _REQUEST,
                    _TRACE,
                    _ATTEST,
                    Assistant(
                        (
                            "{loop.path}. Signed support covers {witness.eligible}. There is no unique heading; nothing filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="competing-witnesses"),
        ),
        Task(
            "verified-canonical",
            (
                (
                    _REQUEST,
                    _TRACE,
                    _ATTEST,
                    _FILE,
                    _CHECK,
                    Assistant(
                        (
                            "The loop is {loop.members}. Verified “{stored.heading}” as the only signed-attested member and the filed heading.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "register-disagrees",
            (
                (
                    _REQUEST,
                    _TRACE,
                    _ATTEST,
                    _FILE,
                    _CHECK,
                    Assistant(
                        (
                            "The signed cycle member is “{witness.canonical}”, but the register shows “{stored.heading}”. The resolution failed verification.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="mismatch"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "edge": (direct_case, _read_edge),
    "trace": (direct_case, _trace_cycle),
    "ledger": (direct_case, _read_attestations),
    "record": (direct_case, _record_resolution),
    "register": (direct_case, _read_resolution),
}
