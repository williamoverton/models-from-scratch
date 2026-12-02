"""Reconcile packets only when independent observations support a common origin."""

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
    """Seed unrelated reference numbers, provenance sources, and physical scan sets."""
    rng = Random(67903)
    refs = iter(rng.sample(range(10000, 99000), 800))
    folders, dossiers, cases = {}, {}, []
    for _ in range(400):
        folder, dossier = (f"{next(refs):05}" for _ in range(2))
        title = rng.choice(
            ("Lantern Walk", "Snow Market", "Night Ferry", "Heron Pond", "The Viaduct")
        )
        editions = rng.sample(("linen", "travel", "collector", "festival", "club"), 2)
        first, second = (f"B{n}" for n in rng.sample(range(100, 1000), 2))
        scenario = rng.choice(
            ("split", "split", "editions", "runs", "conflict", "missing")
        )
        labels = (
            tuple(editions) if scenario == "editions" else (editions[0], editions[0])
        )
        ledger = (first, second if scenario in ("editions", "runs") else first)
        stamps = ledger
        if scenario == "conflict":
            stamps = (first, second)
        elif scenario == "missing":
            stamps = (first, None) if rng.random() < 0.5 else (None, first)

        # Separate handoff scans can repeat a piece; serials are only unique within a batch.
        serials = rng.sample(range(10, 100), 12)
        left = set(serials[: rng.randrange(3, 7)])
        shared = set(rng.sample(sorted(left), rng.randrange(min(3, len(left)) + 1)))
        right = shared.union(serials[6 : 6 + rng.randrange(3, 6)])
        folders[folder] = title, dossier
        dossiers[dossier] = labels, ledger, stamps, left, right
        cases.append({"folder": folder, "dossier": dossier})
    return folders, dossiers, cases


FOLDERS, DOSSIERS, CASES = _fixtures()


def _pair(values):
    """Render source values in the fixed A/B packet order."""
    left, right = values
    return f"A {left or 'unrecorded'} / B {right or 'unrecorded'}"


def _intake(folder):
    """Locate the dossier without treating the shared title as identity evidence."""
    title, dossier = FOLDERS[folder]
    return {"title": title, "dossier": dossier}


def _labels(dossier):
    """Transcribe the edition labels scoped to packet A and packet B."""
    labels, *_ = DOSSIERS[dossier]
    return {"editions": _pair(labels)}


def _scans(dossier):
    """Read the separate handoff scans and their observed batch stamps."""
    _, _, stamps, left, right = DOSSIERS[dossier]
    serials = _pair(tuple(",".join(map(str, sorted(items))) for items in (left, right)))
    return {"stamps": _pair(stamps), "serials": serials}


def _ledger(dossier):
    """Read the packer's lineage register, without interpreting piece serials."""
    _, ledger, _, _, _ = DOSSIERS[dossier]
    return {"batches": _pair(ledger)}


def _compare(dossier):
    """Compare the packing record with independent scans before deduplicating."""
    labels, ledger, stamps, left, right = DOSSIERS[dossier]
    if any(
        stamp is not None and batch != stamp
        for batch, stamp in zip(ledger, stamps, strict=True)
    ):
        finding = "Batch sources disagree; keep the counts separate pending review."
    elif None in stamps:
        finding = "A scan batch is missing; shared origin is unconfirmed. Keep counts separate."
    elif labels[0] != labels[1]:
        finding = "Distinct editions; keep both lots separate. Repeated serials do not prove duplication."
    elif ledger[0] != ledger[1]:
        finding = "Same edition, distinct batches. Do not deduplicate across batches."
    else:
        finding = f"One batch split across two packets: {len(left | right)} unique scanned pieces, {len(left & right)} logged twice."
    return {
        "finding": finding,
        "labels": _pair(labels),
        "packer": _pair(ledger),
        "scans": _pair(stamps),
    }


def _cases(rng, count):
    """Sample the same folders for adjudication and individual evidence reads."""
    return rng.sample(CASES, count)


def _task(task_id, prompts, reply, *calls):
    """Define one provenance intent and its offline trace."""
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


FOLDER = Parameter(("folder", "intake_ref"))
DOSSIER = Parameter(("dossier", "packet_file"))
INTAKE = Call("intake", folder="{folder}")
SCHEMA = Schema(
    id="puzzle_swap_lot_identity_split_evidence",
    tools=(
        Tool(
            "intake",
            ("find_packet_dossier", "read_pair_intake"),
            (
                "Find the title and identity dossier linked to the pair intake.",
                "Look up the packet dossier reference, not lot identity.",
            ),
            (FOLDER,),
        ),
        Tool(
            "compare",
            ("reconcile_packet_identity", "audit_split_lot"),
            (
                "Compare labels, packer lineage and piece scans; count unique pieces for a proven split.",
                "Test shared origin using the packer's record and independently scoped scans.",
            ),
            (DOSSIER,),
        ),
        Tool(
            "labels",
            ("read_packet_editions", "transcribe_edition_tags"),
            (
                "Read the two packets' edition labels.",
                "Transcribe packet A and B edition tags without reconciling identity.",
            ),
            (DOSSIER,),
        ),
        Tool(
            "scans",
            ("read_piece_scans", "list_packet_serials"),
            (
                "List per-packet piece scans and batch stamps.",
                "Return the sorter scans in each packet's own batch namespace.",
            ),
            (DOSSIER,),
        ),
        Tool(
            "ledger",
            ("read_packer_lineage", "get_batch_register"),
            (
                "Quote the batch origin recorded by the packer.",
                "Read the packer's lineage for packets A and B, without interpreting scans.",
            ),
            (DOSSIER,),
        ),
    ),
    tasks=(
        _task(
            "establish_identity",
            (
                "For intake {folder}, are the same-title packets from one split batch or separate lots? Avoid counting any piece twice.",
                "Using {folder}, compare the labels, lineage and independently logged scans. Give a unique scan total only if it's one lot.",
                "Follow {folder} to the packet file and check whether the two lots share an origin. If they do, count distinct scans.",
            ),
            "{audit.finding} Editions: {audit.labels}. Packer: {audit.packer}; scan stamps: {audit.scans}.",
            INTAKE,
            Call("compare", save_as="audit", dossier="{result.dossier}"),
        ),
        _task(
            "locate_before_merge",
            (
                "I've only heard the packets in intake {folder} have the same title. Don't merge; point me to the evidence dossier.",
                "For {folder}, just locate the packet identity file before I consider consolidation. No edits.",
                "Read the dossier reference filed under intake {folder}. A shared title is all I have, so leave the lots alone.",
            ),
            "{result.title} is filed under dossier {result.dossier}. The shared title does not justify a merge.",
            INTAKE,
        ),
        _task(
            "read_labels",
            (
                "On dossier {dossier}, what edition is printed on each packet? Don't infer origin.",
                "Quote the edition tags for A and B on {dossier}. I don't need a scan count.",
                "Read the two packet labels in file {dossier}, regardless of whether they share a title.",
            ),
            "Recorded editions: {result.editions}.",
            Call("labels", dossier="{dossier}"),
        ),
        _task(
            "read_scans",
            (
                "List the piece scan serials for each packet in {dossier} with their batch stamps. Keep the sets separate.",
                "For {dossier}, show the sorter's scans by packet and stamp, not a joined count.",
                "Give me the raw serial lists and scan origins on {dossier}. I want to compare the two sources myself.",
            ),
            "Scan stamps: {result.stamps}. Piece serials: {result.serials}.",
            Call("scans", dossier="{dossier}"),
        ),
        _task(
            "read_lineage",
            (
                "What origins did the packer enter on {dossier}? No need to look at the sorter scans.",
                "Quote just the registered source batches in {dossier} for packets A and B.",
                "Read the packer lineage for {dossier}; don't use title or matching serials to infer a batch.",
            ),
            "The packing register gives {result.batches}.",
            Call("ledger", dossier="{dossier}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "intake": (direct_case, _intake),
    "compare": (direct_case, _compare),
    "labels": (direct_case, _labels),
    "scans": (direct_case, _scans),
    "ledger": (direct_case, _ledger),
}
