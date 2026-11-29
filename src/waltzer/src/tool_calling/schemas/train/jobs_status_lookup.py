from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


STATUSES = {
    "J-101": "queued",
    "J-102": "running",
    "J-103": "failed",
    "J-104": "completed",
    "J-105": "running",
    "J-106": "failed",
}


def cases(rng, count):
    for _ in range(count):
        yield {"job": rng.choice(tuple(STATUSES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(job):
    return f"{job}: {STATUSES[job]}"


JOB_METADATA = {
    "J-101": ("reports", "2026-06-04 08:11 UTC"),
    "J-102": ("imports", "2026-06-04 08:53 UTC"),
    "J-103": ("reports", "2026-06-04 09:17 UTC"),
    "J-104": ("previews", "2026-06-05 13:02 UTC"),
    "J-105": ("documents", "2026-06-06 10:40 UTC"),
    "J-106": ("imports", "2026-06-07 19:35 UTC"),
}
STATUS_GLOSSARY = {
    "queued": "waiting to start",
    "running": "started and not yet finished",
    "failed": "finished without meeting its success conditions",
    "completed": "finished successfully",
}


def registered_job_cases(rng, count):
    for _ in range(count):
        yield {"job_id": rng.choice(tuple(STATUSES))}


def cases_registry_membership(rng, count):
    for _ in range(count):
        yield {
            "job_id": rng.choice(
                tuple(STATUSES) + ("J-100", "J-107", "J-108", "J-109", "J-110", "J-111")
            )
        }


def resolve_registry_membership(job_id):
    return "Yes" if job_id in STATUSES else "No"


def resolve_queue_lookup(job_id):
    return JOB_METADATA[job_id][0]


def cases_status_glossary(rng, count):
    for _ in range(count):
        yield {"status_term": rng.choice(tuple(STATUS_GLOSSARY))}


def resolve_status_glossary(status_term):
    return STATUS_GLOSSARY[status_term]


def resolve_created_at(job_id):
    return JOB_METADATA[job_id][1]


SCHEMA = Schema(
    id="jobs_status_lookup",
    tools=(
        Tool(
            id="jobs_status_lookup",
            names=(
                "lookup_job_status",
                "get_job_status",
                "find_sample_job_status",
                "query_job_status",
                "read_job_status",
                "retrieve_job_status",
                "check_sample_job_status",
                "lookup_status_by_job_id",
                "get_registry_job_status",
                "query_sample_job_registry",
            ),
            descriptions=(
                "Look up a job status in the sample registry.",
                "Find a sample job status by ID.",
                "Return the status of a job in the fixed sample registry.",
                "Query the sample registry for the specified job ID.",
                "Retrieve a sample job status using its identifier.",
                "Read the registered status of a sample job.",
                "Check the fixed sample registry for a job status.",
                "Get the status associated with the supplied sample job ID.",
                "Find the status of the identified job in the sample registry.",
                "Report a job status from the fixed sample registry.",
            ),
            parameters=(Parameter(names=("job", "job_id")),),
        ),
        Tool(
            id="read_sample_job_queue",
            names=("read_sample_job_queue",),
            descriptions=("Look up the queue recorded for a sample job.",),
            parameters=(Parameter(("job_id",)),),
        ),
        Tool(
            id="read_job_status_glossary",
            names=("read_job_status_glossary",),
            descriptions=(
                "Explain what a supplied status term means without looking up any job.",
            ),
            parameters=(Parameter(("status_term",)),),
        ),
        Tool(
            id="find_sample_job_created_at",
            names=("find_sample_job_created_at",),
            descriptions=("Retrieve the creation time of a sample job.",),
            parameters=(Parameter(("job_id",)),),
        ),
        Tool(
            id="check_job_registry_membership",
            names=("check_job_registry_membership",),
            descriptions=(
                "Check whether a job ID exists without showing its recorded fields.",
            ),
            parameters=(Parameter(("job_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="status",
            traces=(
                (
                    User(
                        (
                            "What is the status of job {job} in the sample registry?",
                            "Look up sample job {job} and report its status.",
                            "Find the registered status of {job} in the sample job registry.",
                            "In the sample registry, which status is recorded for job {job}?",
                            "Retrieve the sample registry entry showing the status of job {job}.",
                            "For job {job}, give me its status from the sample registry.",
                            "How is job {job} currently listed in the sample registry?",
                            "Check the sample job registry for the status associated with {job}.",
                            "Report the status recorded against {job} in the sample registry.",
                            "According to the sample registry, what state is job {job} in?",
                            "Consult the sample registry and identify the status of job {job}.",
                            "I need the sample registry status for the job identified as {job}.",
                        )
                    ),
                    Call("jobs_status_lookup"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="registry_membership",
            traces=(
                (
                    User(
                        (
                            "Does {job_id} exist in the sample job registry? Just answer yes or no without any job fields.",
                            "Check whether the registry contains an entry for {job_id}; do not read its status or other fields.",
                        )
                    ),
                    Call("check_job_registry_membership"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_registry_membership,
        ),
        Task(
            id="queue_lookup",
            traces=(
                (
                    User(
                        (
                            "Which queue is recorded for sample job {job_id}?",
                            "Look up the queue assignment of {job_id}, not its execution status.",
                        )
                    ),
                    Call("read_sample_job_queue"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=registered_job_cases,
        ),
        Task(
            id="status_glossary",
            traces=(
                (
                    User(
                        (
                            'What does the job status term "{status_term}" mean in this sample registry’s glossary?',
                            'Define the label "{status_term}" without looking up an individual job.',
                        )
                    ),
                    Call("read_job_status_glossary"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_status_glossary,
        ),
        Task(
            id="created_at",
            traces=(
                (
                    User(
                        (
                            "At what date and time was sample job {job_id} created?",
                            "Read the creation timestamp for {job_id} from the sample registry, not its start or finish time.",
                        )
                    ),
                    Call("find_sample_job_created_at"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=registered_job_cases,
        ),
    ),
)


SIMULATIONS = {
    "jobs_status_lookup": (prepare, resolve),
    "check_job_registry_membership": (direct_case, resolve_registry_membership),
    "read_sample_job_queue": (direct_case, resolve_queue_lookup),
    "read_job_status_glossary": (direct_case, resolve_status_glossary),
    "find_sample_job_created_at": (direct_case, resolve_created_at),
}
