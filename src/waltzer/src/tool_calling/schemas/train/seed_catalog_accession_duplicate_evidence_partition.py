"""Partition duplicate-review evidence without merging seed catalog accessions."""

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


LABEL_PAIRS = (
    ("Harbor", "Harbour"),
    ("Ash Gray", "Ash Grey"),
    ("Silver Bell", "Silver Bell"),
    ("Redcrest", "Red Crest"),
    ("Dove Wing", "Dove Wing"),
    ("Winter Pearl", "Winter Pearle"),
)
TWO = "two packets seen together, one tagged to each accession"
ONE = "one packet seen; no second packet established"
UNKNOWN = "physical evidence inconclusive"


def _fixtures():
    """Generate candidate pairs and distinct physical and documentary evidence files."""
    rng = Random(270604)
    refs = iter(rng.sample(range(11000, 98000), 7200))
    pairs, surveys, witnesses, donors = {}, {}, {}, {}
    for _ in range(1200):
        pair, left, right, survey, witness, donor = (
            f"AR{next(refs)}" for _ in range(6)
        )
        a, b = rng.choice(LABEL_PAIRS)
        pairs[pair] = {
            "first": left,
            "second": right,
            "labels": f"{a} / {b}",
            "survey": survey,
            "donor": donor,
        }
        physical = rng.choice((TWO, ONE, UNKNOWN))
        # The observers share a scene, not transcriptions of one another's evidence.
        possible = (physical, physical, physical, TWO, ONE, UNKNOWN)
        observation = rng.choice(possible)
        independent = rng.choice(possible)
        surveys[survey] = {"observation": observation, "witness": witness}
        witnesses[witness] = independent
        donors[donor] = rng.choice(
            (
                "Same donor card cited twice.",
                "Different donor cards cited.",
                "Only one accession cites a donor card.",
                "Neither accession cites a donor card.",
            )
        )
    return pairs, surveys, witnesses, donors


PAIRS, SURVEYS, WITNESSES, DONORS = _fixtures()


def _cases(rng, count):
    """Sample overlapping review packets without using identifier morphology as evidence."""
    for pair in rng.sample(tuple(PAIRS), count):
        row = PAIRS[pair]
        yield {"pair": pair, **row, "witness": SURVEYS[row["survey"]]["witness"]}


def _pair(pair):
    """Read the two candidate accessions and pointers to their evidence files."""
    return PAIRS[pair]


def _survey(survey):
    """Open the first inspection sheet, not the independent witness account."""
    return SURVEYS[survey]


def _witness(witness):
    """Read the independent account for the same pair and inspection session."""
    return {"observation": WITNESSES[witness]}


def _donor(donor):
    """Read donor-card overlap, which does not establish physical identity."""
    return {"record": DONORS[donor]}


def _partition(witness, observed):
    """Check an independent observation and classify the pair without modifying it."""
    independent = WITNESSES[witness]
    if observed == independent == TWO:
        finding = "Distinct physical accessions: both observers saw one tagged packet per accession together."
    elif observed == independent:
        finding = f"Uncertain duplicate: both observations say '{observed}'; this does not establish duplication."
    else:
        finding = f"Uncertain duplicate: survey says '{observed}'; witness says '{independent}'."
    return {"finding": finding}


def _task(task_id, prompts, *steps, reply):
    """Keep the prompt pool stable across the evidence states for each intent."""
    return Task(task_id, ((User(prompts), *steps, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "seed_catalog_accession_duplicate_evidence_partition",
    (
        Tool(
            "pair",
            ("read_candidate_pair", "duplicate_review_pair"),
            (
                "Read paired accessions, labels and source links.",
                "Find a candidate pair and its evidence refs.",
            ),
            (Parameter(("pair", "review_ref")),),
        ),
        Tool(
            "survey",
            ("read_packet_inspection", "physical_evidence_sheet"),
            (
                "Read observed physical evidence and witness ref.",
                "Open the first packet inspection sheet.",
            ),
            (Parameter(("survey", "inspection_ref")),),
        ),
        Tool(
            "witness",
            ("read_second_account", "witness_observation"),
            (
                "Read the independent observer's account.",
                "Fetch a witness's physical packet observation.",
            ),
            (Parameter(("witness", "witness_ref")),),
        ),
        Tool(
            "donor",
            ("read_donor_card_overlap", "donor_crosswalk"),
            (
                "Compare the pair's donor-card citations.",
                "Read shared or separate donor references.",
            ),
            (Parameter(("donor", "crosswalk_ref")),),
        ),
        Tool(
            "partition",
            ("classify_packet_evidence", "verify_distinct_accessions"),
            (
                "Compare physical evidence with an independent witness; no edits.",
                "Check whether a witness corroborates distinct packets.",
            ),
            (
                Parameter(("witness", "witness_ref")),
                Parameter(("observed", "survey_observation")),
            ),
        ),
    ),
    (
        _task(
            "candidate_labels",
            (
                "Which accession IDs and labels are being compared in review {pair}? No classification needed.",
                "Read candidate pair {pair}; give me its two catalog rows and label names only.",
                "What's already listed as the possible duplicate pair in {pair}? Don't judge physical identity.",
            ),
            Call("pair", pair="{pair}"),
            reply="{result.first} and {result.second}; labels: {result.labels}.",
        ),
        _task(
            "physical_survey",
            (
                "What did the first inspection sheet {survey} actually establish about the physical packets?",
                "Just read inspection sheet {survey}; I don't want a donor or witness inference.",
                "Report the original packet observation from survey {survey}, without classifying the pair.",
            ),
            Call("survey", survey="{survey}"),
            reply="First inspection: {result.observation}.",
        ),
        _task(
            "witness_only",
            (
                "Give me the independent witness's observation from {witness}, without combining accounts.",
                "Look up the second observer's evidence at {witness}. What was seen?",
                "Read just the independent packet account {witness}, not the first inspection.",
            ),
            Call("witness", witness="{witness}"),
            reply="Independent observation: {result.observation}.",
        ),
        _task(
            "donor_only",
            (
                "Do the records cite the same donor card in crosswalk {donor}? Nothing about how many packets exist.",
                "Read the donor crosswalk {donor} and report its documentary overlap only.",
                "Any donor-card relationship noted in {donor}? Keep that separate from physical identity.",
            ),
            Call("donor", donor="{donor}"),
            reply="{result.record} This is donor paperwork, not packet identity.",
        ),
        _task(
            "partition_review",
            (
                "For review {pair}, classify the pair as physically distinct or an uncertain duplicate using the linked inspection and witness. Keep both rows.",
                "Are the two accessions in {pair} supported as separate objects? Verify the physical survey with its independent observer; no merge.",
                "Resolve the physical evidence category in {pair}, not the records themselves. Check the linked survey against the second account.",
            ),
            Call("pair", save_as="candidate", pair="{pair}"),
            Call("survey", save_as="inspection", survey="{candidate.survey}"),
            Call(
                "partition",
                witness="{inspection.witness}",
                observed="{inspection.observation}",
            ),
            reply="{candidate.first} / {candidate.second}: {result.finding} Both records remain unchanged.",
        ),
        _task(
            "hold_name_match",
            (
                "There's a suggestion to merge {pair} based only on similar catalog names. Check the names while I look for packet evidence.",
                "Read the labels for {pair}. We don't have physical evidence and shouldn't use similarity alone to collapse records.",
                "Someone flagged {pair} as duplicate by name. Show me the listed names; don't remove or merge anything.",
            ),
            Call("pair", pair="{pair}"),
            reply="{result.labels}. Name similarity alone doesn't establish a duplicate; preserve {result.first} and {result.second}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "pair": (direct_case, _pair),
    "survey": (direct_case, _survey),
    "witness": (direct_case, _witness),
    "donor": (direct_case, _donor),
    "partition": (direct_case, _partition),
}
