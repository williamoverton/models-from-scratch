"""Trace topic evidence for included newsletter articles at their actual revisions."""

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

TOPICS = ("books", "trails", "music", "gardens")


def _manifest(edition):
    rng = Random(f"merged issue manifest:{edition}")
    return tuple(
        (f"a{key}", str(rng.randint(1, 3))) for key in rng.sample(range(100, 999), 3)
    )


def manifest(edition):
    first, second, excluded = _manifest(edition)
    return {
        "included": f"{first[0]}@{first[1]}, {second[0]}@{second[1]}",
        "dropped": f"{excluded[0]}@{excluded[1]}",
    }


def source(edition, article, revision):
    if not any(article == key for key, _ in _manifest(edition)) or revision not in (
        "1",
        "2",
        "3",
    ):
        return {"topic": "unknown"}
    rng = Random(f"source archive:{edition}:{article}:{revision}")
    return {"topic": rng.choice((*TOPICS, "unknown", "unknown"))}


def preference(reader):
    rng = Random(f"reader topic card:{reader}")
    return {"topic": rng.choice(TOPICS)}


def trace(edition, topic):
    included = _manifest(edition)[:2]
    evidence = [
        (f"{article}@{revision}", source(edition, article, revision)["topic"])
        for article, revision in included
    ]
    matches = [ref for ref, label in evidence if label == topic]
    unknowns = [ref for ref, label in evidence if label == "unknown"]
    verdict = "match" if matches else "unknown" if unknowns else "no match"
    return {
        "sources": ", ".join(f"{ref}: {label}" for ref, label in evidence),
        "verdict": verdict,
    }


def proof(edition, topic):
    rng = Random(f"independent bound-copy review:{edition}:{topic}")
    return {
        "verdict": rng.choice(("match", "match", "no match", "no match", "unreviewed"))
    }


def cases(rng, count, branch=None):
    for _ in range(count):
        while True:
            edition = f"e{rng.randrange(16**7):07x}"
            reader = f"p{rng.randrange(16**6):06x}"
            topic = preference(reader)["topic"]
            if branch is not None:
                verdict = trace(edition, topic)["verdict"]
                if verdict == "unknown":
                    outcome = "unresolved_sources"
                elif proof(edition, topic)["verdict"] != verdict:
                    outcome = "not_corroborated"
                else:
                    outcome = (
                        "confirmed_match" if verdict == "match" else "confirmed_absent"
                    )
                if outcome != branch:
                    continue
            article, revision = rng.choice(_manifest(edition))
            yield {
                "edition": edition,
                "reader": reader,
                "topic": topic,
                "article": article,
                "revision": rng.choice((revision, str(int(revision) % 3 + 1))),
            }
            break


EDITION = Parameter(("edition", "issue_ref"))
ARTICLE = Parameter(("article", "piece_id"))
REVISION = Parameter(("revision", "source_version"))
READER = Parameter(("reader", "profile"))
TOPIC = Parameter(("topic", "subject"))
TRACE = Call("trace", edition="{edition}", topic="{pref.topic}", save_as="audit")
PROOF = Call("proof", edition="{edition}", topic="{pref.topic}", save_as="proof")
CHECK = User(
    (
        "Does merged issue {edition} match {reader}'s preferred topic? Use included source revisions only; cross-check any definite verdict with the bound-copy review.",
        "For {reader} and {edition}, trace the preferred topic through the actual article versions. Flag unknowns and verify a firm result against the bound copy.",
        "Check {reader}'s topic in {edition}. Ignore dropped articles, use included revisions, and require the bound-copy review to corroborate a yes or no.",
    )
)


def branch(name, answer, *steps):
    return Task(
        name,
        (
            (
                CHECK,
                Call("preference", reader="{reader}", save_as="pref"),
                TRACE,
                *steps,
                Assistant(
                    ("Preferred topic: {pref.topic}. {audit.sources}. " + answer,)
                ),
            ),
        ),
        partial(cases, branch=name),
    )


SCHEMA = Schema(
    id="newsletter_edition_merge_topic_provenance",
    tools=(
        Tool(
            "manifest",
            ("read_merge_manifest", "list_edition_inclusions"),
            (
                "Read included revisions and the dropped candidate.",
                "List actual merge membership and source versions.",
            ),
            (EDITION,),
        ),
        Tool(
            "source",
            ("read_source_topic", "get_revision_tag"),
            (
                "Read the topic at one exact source revision.",
                "Find an article version's archived label, if known.",
            ),
            (EDITION, ARTICLE, REVISION),
        ),
        Tool(
            "preference",
            ("read_preferred_topic", "get_reader_subject"),
            (
                "Look up a fictional reader's preferred topic.",
                "Read the subject on the reader's preference card.",
            ),
            (READER,),
        ),
        Tool(
            "trace",
            ("trace_included_topics", "audit_merge_labels"),
            (
                "Join included revisions to source tags and assess a topic.",
                "Trace a topic through the merge's actual source versions.",
            ),
            (EDITION, TOPIC),
        ),
        Tool(
            "proof",
            ("read_bound_copy_review", "lookup_print_proof_topic"),
            (
                "Read the independent bound-copy review for a topic.",
                "Get the separate print review's edition-level verdict.",
            ),
            (EDITION, TOPIC),
        ),
    ),
    tasks=(
        Task(
            "list_merge",
            (
                (
                    User(
                        (
                            "List the included source versions and dropped candidate for {edition}.",
                            "What actually went into {edition}, and what was left out? Include revisions.",
                            "Show {edition}'s merge membership, not the article topics.",
                        )
                    ),
                    Call("manifest", edition="{edition}"),
                    Assistant(
                        ("Included: {result.included}. Dropped: {result.dropped}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "exact_source",
            (
                (
                    User(
                        (
                            "What's the archived topic of {article} revision {revision} in {edition}'s sources?",
                            "Read the source label for {article}@{revision} in {edition}; don't infer inclusion.",
                            "Check {edition}'s source archive for {article}, version {revision}. Is its topic known?",
                        )
                    ),
                    Call(
                        "source",
                        edition="{edition}",
                        article="{article}",
                        revision="{revision}",
                    ),
                    Assistant(
                        (
                            "The archived topic for {article}@{revision} is {result.topic}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "trace_request",
            (
                (
                    User(
                        (
                            "Trace {topic} through {edition}'s included versions. Just show the source-based result.",
                            "Is {topic} supported by the included source revisions in {edition}? Give the labels and unknowns.",
                            "Audit the source tags of the actual articles in {edition} for {topic}; no print review.",
                        )
                    ),
                    Call("trace", edition="{edition}", topic="{topic}"),
                    Assistant(
                        ("{result.sources}. Source-based result: {result.verdict}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "read_print_review",
            (
                (
                    User(
                        (
                            "What did the bound-copy reviewer report for {topic} in {edition}?",
                            "Read the separate print review of {edition} for {topic}; no source audit.",
                            "For {edition} and {topic}, report the print desk's verdict only.",
                        )
                    ),
                    Call("proof", edition="{edition}", topic="{topic}"),
                    Assistant(("Bound-copy review for {topic}: {result.verdict}.",)),
                ),
            ),
            cases,
        ),
        branch(
            "unresolved_sources",
            "No known match, and a missing source label prevents ruling the topic out.",
        ),
        branch(
            "not_corroborated",
            "Source verdict: {audit.verdict}. Bound-copy review: {proof.verdict}. No verified conclusion.",
            PROOF,
        ),
        branch(
            "confirmed_match",
            "An included source supports a match, and the bound-copy review agrees.",
            PROOF,
        ),
        branch(
            "confirmed_absent",
            "Both source labels are known and neither matches; the bound-copy review agrees.",
            PROOF,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "manifest": (direct_case, manifest),
    "source": (direct_case, source),
    "preference": (direct_case, preference),
    "trace": (direct_case, trace),
    "proof": (direct_case, proof),
}
