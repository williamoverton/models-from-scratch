"""Reconcile piece membership after an administrative batch split."""

from functools import partial
from itertools import product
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
    rng = Random(181105)
    states = (
        list(
            product(
                ("single", "duplicate", "absent"),
                ("matching", "missing", "wrong", "wrong_source"),
                (False, True),
            )
        )
        * 192
    )
    rng.shuffle(states)
    refs = iter(rng.sample(range(0x10000, 0x100000), 7 * len(states)))
    manifests, batches, books, projections, filing_refs = {}, {}, {}, {}, {}
    for membership, receipts, agrees in states:
        split, parent, a, b, book, filing, other_source = (
            f"{next(refs):05X}" for _ in range(7)
        )
        n = rng.randint(2, 4)
        all_pieces = [
            f"P{value:03X}"
            for value in rng.sample(range(0x100, 0x1000), n + rng.randint(1, 3))
        ]
        pieces, unrelated = all_pieces[:n], all_pieces[n:]
        a_count = rng.randint(1, n - 1)
        destinations = [a] * a_count + [b] * (n - a_count)
        rng.shuffle(destinations)
        intended = list(zip(pieces, destinations))
        by_batch = {a: [], b: []}
        defect = rng.choice(pieces)
        for piece, child in intended:
            if membership != "absent" or piece != defect:
                by_batch[child].append(piece)
            if membership == "duplicate" and piece == defect:
                by_batch[b if child == a else a].append(piece)
        for piece in unrelated:
            by_batch[rng.choice((a, b))].append(piece)
        for roster in by_batch.values():
            rng.shuffle(roster)
        batches[a], batches[b] = by_batch[a], by_batch[b]
        receipt_defect = rng.choice(pieces)
        moved = [
            (
                piece,
                (b if child == a else a)
                if receipts == "wrong" and piece == receipt_defect
                else child,
            )
            for piece, child in intended
            if receipts != "missing" or piece != receipt_defect
        ]
        rng.shuffle(moved)
        books[book] = {
            "source": other_source if receipts == "wrong_source" else parent,
            "moves": moved,
        }
        manifests[split] = {
            "source": parent,
            "first": a,
            "second": b,
            "pieces": pieces,
            "book": book,
        }
        # Published lineage is a separate view and can disagree even at the same count.
        stale = rng.choice(pieces)
        published = [
            (
                piece,
                (b if child == a else a) if not agrees and piece == stale else child,
            )
            for piece, child in intended
        ]
        rng.shuffle(published)
        projections[filing] = {"lineage": published}
        filing_refs[split] = filing
    return manifests, batches, books, projections, filing_refs


_MANIFESTS, _BATCHES, _BOOKS, _PROJECTIONS, _FILINGS = _fixtures()


def _manifest(split):
    return _MANIFESTS[split]


def _rosters(first, second):
    return {"batches": [(first, _BATCHES[first]), (second, _BATCHES[second])]}


def _receipts(book):
    return _BOOKS[book]


def _reconcile(manifest, rosters, receipts):
    moves = dict(receipts["moves"])
    expected = {}
    for piece in manifest["pieces"]:
        children = [child for child, members in rosters["batches"] if piece in members]
        if len(children) == 2:
            return "duplicate", f"{piece} is in both child batches", {}
        if not children:
            return "missing_membership", f"{piece} is on neither child roster", {}
        (child,) = children
        expected[piece] = child
    if receipts["source"] != manifest["source"]:
        return (
            "receipt_problem",
            f"the transfer book names source {receipts['source']}, not {manifest['source']}",
            {},
        )
    for piece, child in expected.items():
        if piece not in moves:
            return "receipt_problem", f"{piece} has no transfer receipt to {child}", {}
        if moves[piece] != child:
            return (
                "receipt_problem",
                f"the receipt sends {piece} to {moves[piece]}, but the roster has it in {child}",
                {},
            )
    return "", "", expected


def _record(split, book):
    manifest = _MANIFESTS[split]
    if book != manifest["book"]:
        return {"status": "refused"}
    rosters = _rosters(manifest["first"], manifest["second"])
    outcome, _, expected = _reconcile(manifest, rosters, _BOOKS[book])
    if outcome:
        return {"status": "refused"}
    return {"receipt": _FILINGS[split], "recorded": len(expected)}


def _projection(receipt):
    return _PROJECTIONS[receipt]


def _cases(rng, count, *, outcome=None):
    population = []
    for split, manifest in _MANIFESTS.items():
        first, second = manifest["first"], manifest["second"]
        book = manifest["book"]
        rosters = _rosters(first, second)
        receipts = _BOOKS[book]
        route, problem, expected = _reconcile(manifest, rosters, receipts)
        if not route:
            published = dict(_PROJECTIONS[_FILINGS[split]]["lineage"])
            disagreement = next(
                (piece for piece in expected if expected[piece] != published[piece]),
                None,
            )
            if disagreement is None:
                route = "verified"
            else:
                route = "projection_differs"
                problem = (
                    f"{disagreement} belongs in {expected[disagreement]}, "
                    f"but published lineage lists {published[disagreement]}"
                )
        if outcome is None or route == outcome:
            population.append(
                {
                    "split": split,
                    "first": first,
                    "second": second,
                    "book": book,
                    "problem": problem,
                    "manifest_pieces": ", ".join(manifest["pieces"]),
                    "first_members": ", ".join(rosters["batches"][0][1]) or "empty",
                    "second_members": ", ".join(rosters["batches"][1][1]) or "empty",
                    "receipt_moves": "; ".join(
                        f"{piece} to {child}" for piece, child in receipts["moves"]
                    ),
                }
            )
    return rng.sample(population, count)


SPLIT = Parameter(("split", "batch_split"))
FIRST = Parameter(("first", "first_child_batch"))
SECOND = Parameter(("second", "second_child_batch"))
BOOK = Parameter(("book", "transfer_book"))
RECEIPT = Parameter(("receipt", "lineage_filing"))
MANIFEST = Call("manifest", split="{split}", save_as="plan")
RECONCILE = User(
    (
        "File lineage for split {split} only if each manifest piece is in exactly one child batch and has its matching transfer receipt. Ignore unrelated pieces and check the published lineage after filing.",
        "For {split}, record the split if rosters and receipts agree for every listed piece, with no duplicate membership. Leave off-manifest pieces alone and verify the publication.",
        "Reconcile {split} in the batch register, but only with one roster placement and a matching receipt per manifest piece. Don't move or record unrelated stock. Check the filed lineage.",
    )
)


def _reconcile_trace(outcome):
    start = (
        RECONCILE,
        MANIFEST,
        Call(
            "rosters", first="{plan.first}", second="{plan.second}", save_as="observed"
        ),
        Call("receipts", book="{plan.book}", save_as="transfers"),
    )
    if outcome not in ("verified", "projection_differs"):
        return (
            *start,
            Assistant(
                (
                    "Nothing filed for {split}: {problem}. Off-manifest pieces weren't changed.",
                )
            ),
        )
    end = (
        *start,
        Call("record", split="{split}", book="{plan.book}", save_as="filed"),
        Call("projection", receipt="{filed.receipt}", save_as="published"),
    )
    if outcome == "projection_differs":
        return (
            *end,
            Assistant(
                (
                    "The filing reports {filed.recorded} placements, but {problem}. Publication is not verified.",
                )
            ),
        )
    return (
        *end,
        Assistant(
            (
                "Published lineage matches all {filed.recorded} manifest pieces for {split}. Unrelated pieces were left alone.",
            )
        ),
    )


SIMULATIONS = {
    "manifest": (direct_case, _manifest),
    "rosters": (direct_case, _rosters),
    "receipts": (direct_case, _receipts),
    "record": (direct_case, _record),
    "projection": (direct_case, _projection),
}

SCHEMA = Schema(
    id="ceramics_piece_split_batch_lineage",
    offer_all_tools=True,
    tools=(
        Tool(
            "manifest",
            ("read_split_manifest", "get_batch_split_plan"),
            (
                "Read the parent, children, listed pieces and receipt book.",
                "Look up a split's authorized piece list and child batches.",
            ),
            (SPLIT,),
        ),
        Tool(
            "rosters",
            ("read_child_rosters", "list_batch_members"),
            (
                "Read observed memberships for two child batches.",
                "List the pieces currently attached to each named batch.",
            ),
            (FIRST, SECOND),
        ),
        Tool(
            "receipts",
            ("read_transfer_receipts", "get_split_move_book"),
            (
                "Read piece-to-child transfers in a receipt book.",
                "Find the destination evidenced by each transfer receipt.",
            ),
            (BOOK,),
        ),
        Tool(
            "record",
            ("file_split_lineage", "record_batch_split"),
            (
                "File validated manifest lineage using the matching receipt book.",
                "Register supported split placements; return a filing receipt.",
            ),
            (SPLIT, BOOK),
        ),
        Tool(
            "projection",
            ("read_published_lineage", "lookup_split_filing"),
            (
                "Read published piece destinations by filing receipt.",
                "Find the lineage that reached the batch register.",
            ),
            (RECEIPT,),
        ),
    ),
    tasks=(
        *(
            Task(
                outcome, (_reconcile_trace(outcome),), partial(_cases, outcome=outcome)
            )
            for outcome in (
                "duplicate",
                "missing_membership",
                "receipt_problem",
                "projection_differs",
                "verified",
            )
        ),
        Task(
            "planned_split",
            (
                (
                    User(
                        (
                            "Show the parent, child batches and intended pieces on manifest {split}.",
                            "What does {split} cover? List its source batch, children and piece IDs from the manifest only.",
                            "Read the original manifest for split {split}, with no roster checks or changes.",
                        )
                    ),
                    MANIFEST,
                    Assistant(
                        (
                            "{plan.source} split into {plan.first} and {plan.second}. Manifest pieces: {manifest_pieces}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_memberships",
            (
                (
                    User(
                        (
                            "Read the actual piece lists for batches {first} and {second}, without reconciling.",
                            "Which pieces are currently attached to {first} and {second}? List both raw rosters.",
                            "Show the membership in {first} and {second}; keep unrelated and duplicated entries in the lists.",
                        )
                    ),
                    Call("rosters", first="{first}", second="{second}"),
                    Assistant(
                        ("{first}: {first_members}. {second}: {second_members}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_receipts",
            (
                (
                    User(
                        (
                            "Read the piece destinations in transfer receipt book {book} only.",
                            "Which movements are actually receipted in {book}? Don't file lineage.",
                            "List the transfers in {book} as recorded, without inferring missing movements.",
                        )
                    ),
                    Call("receipts", book="{book}"),
                    Assistant(("{receipt_moves}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
