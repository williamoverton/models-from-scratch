"""Extract only role–performer edges supported by the printed bracket scope."""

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


ROLES = ("Spy", "Cook", "Fool", "Clerk", "Duke", "Guard")
PEOPLE = ("Vale", "Kite", "Hall", "Grey", "Moss", "Lowe")
BRANCHES = ("clear", "partial", "opaque", "wrong_key", "stale")
KEY_TEXT = "[roles:names] pairs every role with every name, role first. Keep group and list order. ? means joint scope unreadable."


def _fixtures():
    rng = Random(81701)
    rows, keys, index = {}, {}, {}
    size = 24 * len(BRANCHES)
    blocks = rng.sample(range(0x10000, 0xEFFFF), size)
    key_refs = rng.sample(range(0x10000, 0xEFFFF), size)
    receipts = rng.sample(range(0x10000, 0xEFFFF), size)
    branches = list(BRANCHES) * 24
    rng.shuffle(branches)
    for raw, style, serial, branch in zip(blocks, key_refs, receipts, branches):
        block, key, receipt = f"{raw:x}", f"K{style:x}", f"R{serial:x}"
        r1, r2, r3 = rng.sample(ROLES, 3)
        p1, p2, p3 = rng.sample(PEOPLE, 3)
        first = f"[{r1},{r2}:{p1},{p2}]"
        second_roles = rng.choice(((r2,), (r2, r3)))
        second_people = (
            (p2, p3) if len(second_roles) == 1 else rng.choice(((p2,), (p2, p3)))
        )
        second = f"[{','.join(second_roles)}:{','.join(second_people)}]"
        if branch in {"partial", "opaque"}:
            second = second.replace(":", "?")
        if branch == "opaque":
            first = first.replace(":", "?")
        pair_groups = [
            ((r1, r2), (p1, p2), first),
            (second_roles, second_people, second),
        ]
        if rng.choice((True, False)):
            pair_groups.reverse()
        printed = " ".join(group[2] for group in pair_groups)
        edges = list(
            dict.fromkeys(
                f"{role}>{person}"
                for roles, names, text in pair_groups
                if "?" not in text
                for role in roles
                for person in names
            )
        )
        layout = {"print": printed, "key": key}
        keys[key] = {
            "scope": "other block" if branch == "wrong_key" else block,
            "rule": KEY_TEXT,
        }
        intended = ";".join(edges) if branch in {"clear", "partial", "stale"} else ""
        if intended:
            index[receipt] = {
                "edges": ";".join(reversed(edges)) if branch == "stale" else intended
            }
        note = rng.choice(("left column", "facing cast page", "reverse of title leaf"))
        rows[block] = (branch, layout, intended, receipt, note)
    return rows, keys, index


ROWS, KEYS, INDEX = _fixtures()


def _layout(block):
    return ROWS[block][1]


def _key(key):
    return KEYS[key]


def _record(block, edges):
    _, _, expected, receipt, _ = ROWS[block]
    if expected and expected == edges:
        return {"receipt": receipt}
    return {"status": "not filed"}


def _index(receipt):
    return INDEX.get(receipt, {"status": "not indexed"})


def _location(block):
    return {"location": ROWS[block][4]}


def _cases(rng, count, *, branch=None, indexed=False):
    pool = [
        block
        for block, row in ROWS.items()
        if (branch is None or row[0] == branch) and (not indexed or row[2])
    ]
    for block in rng.choices(pool, k=count):
        _, layout, edges, receipt, _ = ROWS[block]
        yield {"block": block, "key": layout["key"], "edges": edges, "receipt": receipt}


REVIEW = User(
    (
        "Index the supported role credits in {block} using its own key. Keep first occurrence order, skip unclear groups, and check any filing.",
        "For {block}, use a key that applies to the block. File only clear role-to-performer pairs in source order, once per pair, then verify.",
        "File the unambiguous role credits from {block} if its key applies. Preserve order and collapse later repeats; read back anything filed.",
    )
)
LAYOUT = Call("layout", block="{block}", save_as="layout")
REPLIES = {
    "clear": "The index matches all supported pairs in first printed order.",
    "partial": "Verified the clear pairs in order. I left out the group marked ? because its scope is unreadable.",
    "opaque": "Nothing filed. Both groups have unreadable scope, so their neighbors cannot establish any pairs.",
    "wrong_key": "Nothing filed. The returned key applies to a different block, so it cannot establish these pairs.",
    "stale": "Verification failed: the index contains the pairs in a different order from the first printed occurrences.",
}


def _review(branch):
    steps = (REVIEW, LAYOUT, Call("key", key="{layout.key}", save_as="rule"))
    if branch in {"clear", "partial", "stale"}:
        steps += (
            Call("record", block="{block}", edges="{edges}", save_as="filing"),
            Call("index", receipt="{filing.receipt}", save_as="index"),
        )
    return Task(
        branch,
        ((*steps, Assistant((REPLIES[branch],))),),
        partial(_cases, branch=branch),
    )


def _lookup(name, prompts, call, reply, cases=_cases):
    return Task(name, ((User(prompts), call, Assistant((reply,))),), cases)


BLOCK = Parameter(("block", "credit_panel"))
SCHEMA = Schema(
    id="playbill_index_role_credit_many_to_many",
    tools=(
        Tool(
            "layout",
            ("read_credit_brackets", "transcribe_credit_panel"),
            (
                "Read ordered bracket text and its key reference.",
                "Transcribe a credit block without interpreting links.",
            ),
            (BLOCK,),
        ),
        Tool(
            "key",
            ("read_bracket_key", "lookup_credit_notation"),
            (
                "Read scope and pairing rules by key reference.",
                "Look up the notation guide and block it applies to.",
            ),
            (Parameter(("key", "notation_ref")),),
        ),
        Tool(
            "record",
            ("file_role_edges", "write_credit_pairs"),
            (
                "File ordered role>name pairs separated by semicolons.",
                "Store ordered role>name links joined with semicolons.",
            ),
            (BLOCK, Parameter(("edges", "ordered_pairs"))),
        ),
        Tool(
            "index",
            ("read_credit_edges", "lookup_role_filing"),
            (
                "Read ordered pairs in the index by receipt.",
                "Look up the index's actual sequence for a role filing.",
            ),
            (Parameter(("receipt", "filing_ref")),),
        ),
        Tool(
            "location",
            ("read_panel_location", "locate_credit_panel"),
            (
                "Read the panel's physical location in the playbill.",
                "Find where a credit block was printed.",
            ),
            (BLOCK,),
        ),
    ),
    tasks=(
        *(_review(branch) for branch in BRANCHES),
        _lookup(
            "raw_layout",
            (
                "Read the bracket text in {block}, without resolving roles.",
                "Print the transcription of {block} as it stands.",
                "What do the original brackets in {block} say?",
            ),
            LAYOUT,
            "Printed: {layout.print}.",
        ),
        _lookup(
            "notation",
            (
                "Which block does notation key {key} cover, and what does it mean?",
                "Read key {key} before I interpret any bracket groups.",
                "Show the scope and pairing rule of {key}.",
            ),
            Call("key", key="{key}"),
            "Scope: {result.scope}. {result.rule}",
        ),
        _lookup(
            "indexed_order",
            (
                "What pair sequence is indexed for {receipt}?",
                "Open role filing {receipt} without updating it.",
                "Show the current order of pairs under {receipt}.",
            ),
            Call("index", receipt="{receipt}"),
            "Indexed order: {result.edges}.",
            partial(_cases, indexed=True),
        ),
        _lookup(
            "physical_location",
            (
                "Where in the playbill is block {block}?",
                "Locate the physical panel {block}, not its credits.",
                "What's the print location for credit panel {block}?",
            ),
            Call("location", block="{block}"),
            "Print location: {result.location}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "layout": (direct_case, _layout),
    "key": (direct_case, _key),
    "record": (direct_case, _record),
    "index": (direct_case, _index),
    "location": (direct_case, _location),
}
