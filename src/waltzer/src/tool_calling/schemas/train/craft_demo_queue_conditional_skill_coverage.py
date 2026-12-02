"""Order craft demos by verified, technique-specific mentorship."""

from itertools import permutations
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


def _queues():
    rng = Random(51448)
    refs = rng.sample(range(10000, 99999), 490)
    people = ("Nia", "Micah", "Ari", "Fern", "Kim", "Dara", "Jules", "Paz")
    skills = ("fold", "coil", "stamp", "braid", "print", "knot", "weave")
    for ref in refs:
        a, b, c, d = rng.sample(people, 4)
        x, y, z = rng.sample(skills, 3)
        needs = {b: x, c: y}
        mentors = {a: {x}, b: {y}}
        title = d
        motif = rng.randrange(5)
        if motif == 0:
            needs[d] = z
            mentors[c] = {z}
        elif motif == 1:
            mentors[d] = {x, y}
        elif motif == 2:
            needs[a] = y
            # A needs B for y while B needs A for x.
        elif motif == 3:
            mentors[b] = {z}
            title = b
        else:
            needs[d] = x
            mentors[c] = {x}
        members = (a, b, c, d)
        yield (
            f"C{ref}",
            {
                "members": members,
                "needs": needs,
                "mentors": mentors,
                "title": title,
                "roster_rev": f"e{rng.randrange(100, 999)}",
                "need_rev": f"n{rng.randrange(100, 999)}",
                "filed": rng.sample(members, 4),
                "observed": rng.sample(members, 4),
            },
        )


QUEUES = dict(_queues())


def _format(order):
    return " > ".join(order)


def _filed(queue):
    return {"order": _format(QUEUES[queue]["filed"])}


def _expertise(queue):
    row = QUEUES[queue]
    cards = ", ".join(
        f"{name}:{'/'.join(sorted(row['mentors'].get(name, ()))) or '-'}"
        for name in sorted(row["members"])
    )
    return {
        "rev": row["roster_rev"],
        "verified": cards,
        "title": f"{row['title']} (demo lead)",
    }


def _needs(queue):
    row = QUEUES[queue]
    requests = ", ".join(
        f"{name}:{skill}" for name, skill in sorted(row["needs"].items())
    )
    return {"rev": row["need_rev"], "learners": requests}


def _providers(row, learner, skill):
    return {
        name
        for name, skills in row["mentors"].items()
        if name != learner and skill in skills
    }


def _conflicts(row, order):
    if len(order) != len(row["members"]) or set(order) != set(row["members"]):
        return ["Expected each queue member once"]
    earlier = set()
    conflicts = []
    for name in order:
        skill = row["needs"].get(name)
        if skill:
            eligible = _providers(row, name, skill)
            if not eligible:
                conflicts.append(f"{name} needs {skill}, no verified mentor in queue")
            elif not earlier & eligible:
                conflicts.append(f"{name} needs a verified {skill} mentor earlier")
        earlier.add(name)
    return conflicts


def _validate(queue, order):
    conflicts = _conflicts(QUEUES[queue], order.split(" > "))
    return {
        "finding": "; ".join(conflicts)
        if conflicts
        else "Order covers every learner's technique"
    }


def _derive(queue, roster_rev, need_rev):
    row = QUEUES[queue]
    if (roster_rev, need_rev) != (row["roster_rev"], row["need_rev"]):
        return {"finding": "Roster or learner request revision is stale"}
    missing = sorted(
        {
            skill
            for name, skill in row["needs"].items()
            if not _providers(row, name, skill)
        }
    )
    if missing:
        return {"finding": f"No order: no verified mentor for {', '.join(missing)}"}
    orders = (
        order
        for order in permutations(sorted(row["members"]))
        if not _conflicts(row, order)
    )
    best = next(orders, None)
    if best is None:
        return {"finding": "No order: mentor-before-learner requirements form a cycle"}
    return {"finding": f"Feasible order: {_format(best)}"}


def _cases(rng, count):
    for queue in rng.sample(list(QUEUES), count):
        yield {"queue": queue, "observed": _format(QUEUES[queue]["observed"])}


KEY = Parameter(("queue", "demo_list_id"))
CARDS = Call("cards", queue="{queue}", save_as="skills")
NEEDS = Call("needs", queue="{queue}", save_as="learners")
FILED = Call("filed", queue="{queue}", save_as="file")

SCHEMA = Schema(
    "craft_demo_queue_conditional_skill_coverage",
    (
        Tool(
            "filed",
            ("read_submitted_queue", "get_filed_lineup"),
            (
                "Read the filed demo order without changing it.",
                "Retrieve the order currently submitted.",
            ),
            (KEY,),
        ),
        Tool(
            "cards",
            ("read_technique_cards", "get_verified_mentors"),
            (
                "Read demonstrated techniques and revision; titles are separate.",
                "List verified mentor skills, not job-title guesses.",
            ),
            (KEY,),
        ),
        Tool(
            "needs",
            ("read_novice_techniques", "get_learning_requests"),
            (
                "Read each learner's required technique and request revision.",
                "List technique-specific learner requests.",
            ),
            (KEY,),
        ),
        Tool(
            "validate",
            ("validate_demo_order", "check_mentor_coverage"),
            (
                "Check a supplied order separated by ' > ' for verified mentors before learners.",
                "Verify technique coverage for the exact supplied lineup, without editing.",
            ),
            (KEY, Parameter(("order", "lineup"))),
        ),
        Tool(
            "derive",
            ("derive_covered_order", "find_mentored_lineup"),
            (
                "Find one feasible order or explain impossibility using both current revisions.",
                "Preview a lineup satisfying verified mentor-before-learner rules.",
            ),
            (
                KEY,
                Parameter(("roster_rev", "skill_card_revision")),
                Parameter(("need_rev", "request_revision")),
            ),
        ),
    ),
    (
        Task(
            "filed_read_only",
            (
                (
                    User(
                        (
                            "Read back the filed queue {queue}; I don't have authority to reorder it.",
                            "Just show the already submitted lineup for {queue}, not a replacement.",
                            "What's the filed order for {queue}? No changes yet.",
                        )
                    ),
                    FILED,
                    Assistant(("Filed order: {file.order}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verified_expertise",
            (
                (
                    User(
                        (
                            "Show verified mentor techniques in {queue}. Don't infer a skill from anyone's title.",
                            "Which craft skills are actually verified for {queue}? I don't want a queue recommendation.",
                            "Read the signed technique cards for {queue}, separating the demo lead title from proof.",
                        )
                    ),
                    CARDS,
                    Assistant(
                        (
                            "Verified techniques: {skills.verified}. Title only: {skills.title}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "learner_requests",
            (
                (
                    User(
                        (
                            "List the novice technique requests for {queue}, not the mentor cards.",
                            "Which technique does each learner in {queue} need covered?",
                            "Read the learner requests on file for {queue}. Don't rearrange the line.",
                        )
                    ),
                    NEEDS,
                    Assistant(("Learner requests: {learners.learners}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_validation",
            (
                (
                    User(
                        (
                            "Check {queue}'s filed order against the independent skill cards and learner requests. Don't reorder.",
                            "Will the lineup already on file for {queue} put a verified mentor before each learner in the right technique?",
                            "Audit the submitted {queue} order as is. Is technique coverage sufficient?",
                        )
                    ),
                    FILED,
                    Call("validate", queue="{queue}", order="{file.order}"),
                    Assistant(("{result.finding}. Filed order unchanged.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "observed_validation",
            (
                (
                    User(
                        (
                            "I saw this actual lineup for {queue}: {observed}. Check its technique coverage as observed.",
                            "For {queue}, validate the order I wrote down, {observed}, not the filed queue.",
                            "Does the independent floor tally for {queue}, {observed}, put verified mentors before their learners?",
                        )
                    ),
                    Call("validate", queue="{queue}", order="{observed}"),
                    Assistant(("{result.finding}. Nothing changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "derive_preview",
            (
                (
                    User(
                        (
                            "For {queue}, give me one order with a verified mentor earlier for every learner, or explain why none works. Preview only.",
                            "Can {queue} be ordered so each learner has already seen a mentor in that technique? Don't publish a new lineup.",
                            "Use current learner requests and confirmed skills to suggest an order for {queue}, or report what's blocking one.",
                        )
                    ),
                    CARDS,
                    NEEDS,
                    Call(
                        "derive",
                        queue="{queue}",
                        roster_rev="{skills.rev}",
                        need_rev="{learners.rev}",
                    ),
                    Assistant(("{result.finding}. No lineup changed.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("filed", _filed),
        ("cards", _expertise),
        ("needs", _needs),
        ("validate", _validate),
        ("derive", _derive),
    )
}
