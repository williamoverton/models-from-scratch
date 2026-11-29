from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


DEPARTMENTS = {
    "pothole": "Public Works",
    "missed waste collection": "Sanitation",
    "broken park bench": "Parks",
    "noise complaint": "Code Enforcement",
}


def cases(rng, count):
    for _ in range(count):
        yield {"category": rng.choice(tuple(DEPARTMENTS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(category):
    return DEPARTMENTS[category]


REPORT_FIELDS = {
    "pothole": "street, nearest cross street, and affected lane",
    "missed waste collection": "collection address, scheduled date, and bin type",
    "broken park bench": "park name, bench location, and description of damage",
    "noise complaint": "incident location, start time, and description of noise",
}


def resolve_report_fields(category):
    return REPORT_FIELDS[category]


RESPONSE_TARGETS = {
    ("pothole", "routine"): "5 working days",
    ("pothole", "urgent"): "4 hours",
    ("missed waste collection", "routine"): "2 working days",
    ("broken park bench", "urgent"): "1 working day",
    ("broken park bench", "routine"): "10 working days",
    ("noise complaint", "routine"): "3 working days",
}


def response_target_cases(rng, count):
    for _ in range(count):
        category, severity = rng.choice(tuple(RESPONSE_TARGETS))
        yield {"category": category, "severity": severity}


def resolve_response_target(category, severity):
    return RESPONSE_TARGETS[category, severity]


TICKET_STATUS = {
    "C-106": "awaiting triage",
    "C-212": "assigned to a crew",
    "C-340": "waiting for replacement parts",
    "C-518": "repair complete",
    "C-729": "duplicate closed",
}


def ticket_status_cases(rng, count):
    for _ in range(count):
        yield {"ticket_id": rng.choice(tuple(TICKET_STATUS))}


def resolve_ticket_status(ticket_id):
    return TICKET_STATUS[ticket_id]


FACILITY_DISTRICTS = {
    "4 Alderbank Civic Walk": "District 1 (North)",
    "16 Birchmere Market Arcade": "District 2 (East)",
    "30 Cedar Hollow Library Square": "District 2 (East)",
    "5 Willow Reach Pavilion Way": "District 3 (West)",
    "90 Fernmere Arts Terrace": "District 4 (South)",
}


def service_district_cases(rng, count):
    for _ in range(count):
        yield {"address": rng.choice(tuple(FACILITY_DISTRICTS))}


def resolve_service_district(address):
    return FACILITY_DISTRICTS[address]


SCHEMA = Schema(
    id="civic_service_jurisdiction",
    tools=(
        Tool(
            id="civic_service_jurisdiction",
            names=(
                "lookup_service_department",
                "identify_responsible_department",
                "find_civic_service_department",
                "route_sample_service_category",
                "get_department_for_service",
                "lookup_civic_category_owner",
                "resolve_service_jurisdiction",
                "find_service_routing_department",
                "query_sample_service_routing",
                "identify_service_category_department",
            ),
            descriptions=(
                "Look up the department responsible for a service category in the sample routing table.",
                "Identify the department handling a service category.",
                "Find the department assigned to the category in the sample routing table.",
                "Resolve a civic service category to its sample department.",
                "Return the responsible department for the given sample service category.",
                "Query the fixed civic service routing table by category.",
                "Identify which sample department handles the specified service issue.",
                "Retrieve the department mapped to a civic service category.",
                "Find the category's department using the sample jurisdiction mapping.",
                "Look up the assigned department in the sample service routing.",
            ),
            parameters=(Parameter(names=("category", "service_category")),),
        ),
        Tool(
            id="check_service_response_target",
            names=("check_service_response_target",),
            descriptions=("Return the expected response time for a request category.",),
            parameters=(
                Parameter(("category",)),
                Parameter(("severity",)),
            ),
        ),
        Tool(
            id="list_service_report_fields",
            names=("list_service_report_fields",),
            descriptions=(
                "Show which form fields a particular service report requires.",
            ),
            parameters=(Parameter(("category",)),),
        ),
        Tool(
            id="lookup_service_district_by_address",
            names=("lookup_service_district_by_address",),
            descriptions=("Return an address's municipal service district.",),
            parameters=(Parameter(("address",)),),
        ),
        Tool(
            id="read_service_ticket_status",
            names=("read_service_ticket_status",),
            descriptions=(
                "Retrieve the progress status of a previously logged report.",
            ),
            parameters=(Parameter(("ticket_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="department",
            traces=(
                (
                    User(
                        (
                            "Service routing: pothole=Public Works; missed waste collection=Sanitation; broken park bench=Parks; noise complaint=Code Enforcement. Which department handles {category}?",
                            "Using the routing table pothole: Public Works, missed waste collection: Sanitation, broken park bench: Parks, noise complaint: Code Enforcement, find the department for {category}.",
                            "Who should receive a {category} report? The sample assigns potholes to Public Works, missed waste collection to Sanitation, broken park benches to Parks, and noise complaints to Code Enforcement.",
                            "For {category}, name the responsible department from this mapping: Public Works handles pothole; Sanitation handles missed waste collection; Parks handles broken park bench; Code Enforcement handles noise complaint.",
                            "A resident reports {category}. Route it using pothole → Public Works, missed waste collection → Sanitation, broken park bench → Parks, and noise complaint → Code Enforcement.",
                            "In the sample, Parks owns broken park bench and Code Enforcement owns noise complaint; pothole belongs to Public Works and missed waste collection to Sanitation. Identify the owner of {category}.",
                            "Consult this service directory to answer for {category}: pothole/Public Works, missed waste collection/Sanitation, broken park bench/Parks, noise complaint/Code Enforcement. Which department?",
                            "The issue is {category}. The routing assignments are Public Works for pothole, Sanitation for missed waste collection, Parks for broken park bench, and Code Enforcement for noise complaint. Return its department.",
                            "Determine the destination for {category} using the following category-to-department pairs: noise complaint—Code Enforcement; broken park bench—Parks; missed waste collection—Sanitation; pothole—Public Works.",
                            "If the category is {category}, which department is assigned? Sample rules: pothole is Public Works, missed waste collection is Sanitation, broken park bench is Parks, noise complaint is Code Enforcement.",
                            "Department lookup requested for {category}: Code Enforcement takes noise complaint, Parks takes broken park bench, Sanitation takes missed waste collection, and Public Works takes pothole. Give the matching department.",
                            "Given the sample service assignments of pothole to Public Works, missed waste collection to Sanitation, broken park bench to Parks, and noise complaint to Code Enforcement, where should {category} be routed?",
                            "Match {category} to its department: Public Works (pothole), Sanitation (missed waste collection), Parks (broken park bench), Code Enforcement (noise complaint).",
                            "Our sample routing table lists noise complaint under Code Enforcement, pothole under Public Works, broken park bench under Parks, and missed waste collection under Sanitation. Which entry owns {category}?",
                        )
                    ),
                    Call("civic_service_jurisdiction"),
                    Assistant(
                        (
                            "The department is {result}.",
                            "Responsible department: {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="report_fields",
            traces=(
                (
                    User(
                        (
                            "I am filling out a {category} report. Which information is required on the sample form?",
                            "Before I submit a {category} request, tell me which fields the fictional service form requires.",
                        )
                    ),
                    Call("list_service_report_fields"),
                    Assistant(("Required fields: {result}.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="response_target",
            traces=(
                (
                    User(
                        (
                            "What response time is expected for a {category} ticket at {severity} severity according to the fictional service charter?",
                            "Read the sample response-time target for a {severity}-severity {category} report, rather than its routing department.",
                        )
                    ),
                    Call("check_service_response_target"),
                    Assistant(("Target response time: {result}.",)),
                ),
            ),
            cases=response_target_cases,
        ),
        Task(
            id="ticket_status",
            traces=(
                (
                    User(
                        (
                            "What is the current status of sample service ticket {ticket_id}?",
                            "Report the latest progress recorded for {ticket_id} in the fictional service queue. Do not open another ticket.",
                        )
                    ),
                    Call("read_service_ticket_status"),
                    Assistant(("Recorded ticket status: {result}.",)),
                ),
            ),
            cases=ticket_status_cases,
        ),
        Task(
            id="service_district",
            traces=(
                (
                    User(
                        (
                            "Which municipal service district contains {address} in the fictional address register?",
                            "Look up the sample service district number for the civic facility at {address}, not a department.",
                        )
                    ),
                    Call("lookup_service_district_by_address"),
                    Assistant(("The sample district is {result}.",)),
                ),
            ),
            cases=service_district_cases,
        ),
    ),
)


SIMULATIONS = {
    "civic_service_jurisdiction": (prepare, resolve),
    "list_service_report_fields": (prepare, resolve_report_fields),
    "check_service_response_target": (prepare, resolve_response_target),
    "read_service_ticket_status": (prepare, resolve_ticket_status),
    "lookup_service_district_by_address": (prepare, resolve_service_district),
}
