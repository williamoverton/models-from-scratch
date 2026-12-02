"""Distinguish the fair's host from beneficiary statements filed by individual stalls."""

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


_STALLS = (
    "Beech Pages",
    "Sea Glass Zines",
    "Fennel Press",
    "Tern Books",
    "Mouse Ink",
    "Hill Folio",
    "Marsh Print",
    "Fig Comics",
    "Moss Pages",
    "Grove Editions",
    "Rain Books",
    "Mint Zines",
)
_GROUPS = (
    "Alder Reading Club",
    "Fen Library Friends",
    "Little Loom Arts",
    "Rose Book Bus",
    "Pond Story Circle",
    "Owl Reading Room",
    "Elm Literacy Guild",
    "Bramble Print Club",
)
_NOT_FUNDRAISING = "not fundraising"


def _fixtures():
    rng = Random("fair beneficiary declarations")
    refs = iter(rng.sample(range(0x10000, 0x100000), 5 * 384))
    listings, charters, filings, signs, programmes = {}, {}, {}, {}, {}
    for _ in range(384):
        listing, charter, filing, signs_ref, programme = (
            f"{next(refs):05X}" for _ in range(5)
        )
        stalls = rng.sample(_STALLS, 2)
        host, local, other, alternate = rng.sample(_GROUPS, 4)
        listings[listing] = {"charter": charter, "filing": filing, "signs": signs_ref}
        charters[charter] = {"host": host}
        candidates = (local, other, host, None, _NOT_FUNDRAISING)
        filed, posted = {}, {}
        for stall in stalls:
            filed[stall] = rng.choice(candidates)
            posted[stall] = (
                filed[stall]
                if rng.randrange(3)
                else rng.choice(
                    [item for item in (*candidates, alternate) if item != filed[stall]]
                )
            )
        filings[filing], signs[signs_ref] = filed, posted
        programmes[programme] = {
            "supporter": rng.choice((host, local, other, alternate)),
            "credit": rng.choice(("paper donor", "poster printer", "reading sponsor")),
        }
    return listings, charters, filings, signs, programmes


_LISTINGS, _CHARTERS, _FILINGS, _SIGNS, _PROGRAMMES = _fixtures()


def _listing(listing):
    return _LISTINGS[listing]


def _charter(charter):
    return _CHARTERS[charter]


def _filing(filing):
    return _FILINGS[filing]


def _signs(signs):
    return _SIGNS[signs]


def _programme(programme):
    return _PROGRAMMES[programme]


def _claim(value, missing):
    return value if value is not None else missing


def _cases(rng, count):
    for listing, programme in rng.sample(list(zip(_LISTINGS, _PROGRAMMES)), count):
        entry = _listing(listing)
        filed, posted = _filing(entry["filing"]), _signs(entry["signs"])
        claims = "; ".join(
            f"{stall}: {_claim(value, 'no beneficiary statement filed')}"
            for stall, value in sorted(filed.items())
        )
        sign_text = "; ".join(
            f"{stall}: {_claim(value, 'no observed claim')}"
            for stall, value in sorted(posted.items())
        )
        checks = []
        for stall, declared in sorted(filed.items()):
            shown = posted[stall]
            if declared is None or shown is None:
                details = f"filing {_claim(declared, 'missing')}, sign claim {_claim(shown, 'missing')}; not verifiable"
            elif shown != declared:
                details = f"filing {declared}, sign {shown}; they differ"
            else:
                details = f"both say {declared}"
            checks.append(f"{stall}: {details}.")
        yield {
            "listing": listing,
            "programme": programme,
            **entry,
            "claims": claims,
            "posted": sign_text,
            "audit": " ".join(checks),
        }


_LISTING = Call("listing", save_as="index", listing="{listing}")
_FILES = Call("filing", save_as="declarations", filing="{index.filing}")

SCHEMA = Schema(
    id="book_fair_listing_fundraiser_beneficiary_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "listing",
            ("read_fundraiser_index", "lookup_fair_evidence_refs"),
            (
                "Find charter, stall filing and sign observation refs for a listing.",
                "Read the fair listing's evidence references, not beneficiary claims.",
            ),
            (Parameter(("listing", "listing_ref")),),
        ),
        Tool(
            "charter",
            ("read_named_host", "lookup_event_charter"),
            (
                "Read the event host named in the charter.",
                "Get the organiser of the fair, not any stall beneficiary.",
            ),
            (Parameter(("charter", "charter_ref")),),
        ),
        Tool(
            "filing",
            ("read_stall_declarations", "lookup_filed_beneficiaries"),
            (
                "Read filed beneficiary claims by stall; null means no statement.",
                "Get stall declarations, including explicit not fundraising and unfiled claims.",
            ),
            (Parameter(("filing", "declaration_ref")),),
        ),
        Tool(
            "signs",
            ("read_observed_signs", "inspect_public_stall_claims"),
            (
                "Read independently observed sign claims by stall; null means no claim observed.",
                "Get what stalls display publicly, separately from their filings.",
            ),
            (Parameter(("signs", "sign_check_ref")),),
        ),
        Tool(
            "programme",
            ("read_programme_credit", "lookup_fair_supporter"),
            (
                "Read a supporter and their programme credit, not their beneficiary status.",
                "Find who is credited for a contribution to the fair programme.",
            ),
            (Parameter(("programme", "programme_ref")),),
        ),
    ),
    tasks=(
        Task(
            "separate_host_and_beneficiaries",
            (
                (
                    User(
                        (
                            "For listing {listing}, who's the fair host and what beneficiary does each stall declare? Flag missing filings.",
                            "Using {listing}, separate the named event host from each stall's filed claim. Don't fill gaps from the host name.",
                            "Give me host and stall-by-stall beneficiary claims for {listing}, including absent statements.",
                        )
                    ),
                    _LISTING,
                    Call("charter", save_as="event", charter="{index.charter}"),
                    _FILES,
                    Assistant(
                        ("Event host: {event.host}. Stall declarations: {claims}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "host_only",
            (
                (
                    User(
                        (
                            "Who does charter {charter} name as host of the fair?",
                            "Read only the event host from charter {charter}.",
                            "Who's the organiser of record in {charter}, regardless of who the stalls fundraise for?",
                        )
                    ),
                    Call("charter", charter="{charter}"),
                    Assistant(("The charter names {result.host} as event host.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "filings_only",
            (
                (
                    User(
                        (
                            "Read stall declarations {filing}. Which beneficiaries did the stalls actually file? Include blanks.",
                            "Transcribe the stall claims from {filing}, marking unfiled statements as missing.",
                            "For filing {filing}, give each stall's declaration only, without a host lookup.",
                        )
                    ),
                    Call("filing", filing="{filing}"),
                    Assistant(("Filed: {claims}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "signs_only",
            (
                (
                    User(
                        (
                            "What beneficiary claims were observed in sign check {signs}? Include stalls with no observed claim.",
                            "Read the public stall wording from {signs}; don't assume the filings match.",
                            "List what each stall publicly claimed according to {signs}, including missing signs or claims.",
                        )
                    ),
                    Call("signs", signs="{signs}"),
                    Assistant(("Observed: {posted}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_public_claims",
            (
                (
                    User(
                        (
                            "Check whether each stall on {listing} publicly claims the same beneficiary as it filed. Flag gaps or disagreements.",
                            "Compare the filings for {listing} with its sign observations, stall by stall.",
                            "Audit public beneficiary claims for {listing} against the declarations. Don't infer a match from missing records.",
                        )
                    ),
                    _LISTING,
                    _FILES,
                    Call("signs", signs="{index.signs}"),
                    Assistant(("{audit}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "supporter_credit",
            (
                (
                    User(
                        (
                            "What's the supporter credit on programme {programme}?",
                            "For {programme}, who was credited and in what role?",
                            "Read the programme credit {programme}; I'm asking about support, not donations to beneficiaries.",
                        )
                    ),
                    Call("programme", programme="{programme}"),
                    Assistant(("{result.supporter} is credited as {result.credit}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "listing": (direct_case, _listing),
    "charter": (direct_case, _charter),
    "filing": (direct_case, _filing),
    "signs": (direct_case, _signs),
    "programme": (direct_case, _programme),
}
