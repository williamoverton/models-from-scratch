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


TARIFFS = {
    "standard": "0.22",
    "night": "0.12",
    "peak": "0.35",
    "green": "0.26",
    "weekend": "0.18",
}


def cases(rng, count):
    for _ in range(count):
        yield {"tariff": rng.choice(tuple(TARIFFS))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"tariff": case["tariff"]})


def resolve(tariff):
    return f"The {tariff} sample tariff rate is ${TARIFFS[tariff]} per kWh."


_TARIFF_DETAILS = {
    "standard": (
        "$0.48",
        "2026-09-01",
        "bank transfer; direct debit",
        "Millwick; Greybend",
    ),
    "night": ("$0.62", "2026-10-15", "direct debit", "Millwick; Northmere"),
    "peak": ("$0.34", "2026-08-01", "card; direct debit", "Greybend"),
    "green": ("$0.56", "2026-11-01", "card; bank transfer", "Northmere; Foxwell"),
    "weekend": ("$0.41", "2026-09-15", "card", "Foxwell; Greybend"),
}


def _lookup_tariff_standing_charge(tariff):
    return f"{_TARIFF_DETAILS[tariff][0]} per day"


def _read_tariff_revision_date(tariff):
    return _TARIFF_DETAILS[tariff][1]


def _get_tariff_payment_methods(tariff):
    return _TARIFF_DETAILS[tariff][2]


def _search_tariff_service_areas(tariff):
    return _TARIFF_DETAILS[tariff][3]


SCHEMA = Schema(
    id="energy_tariff_rate_lookup",
    tools=(
        Tool(
            id="energy_tariff_rate_lookup",
            names=(
                "lookup_sample_tariff_rate",
                "get_sample_energy_rate",
                "find_sample_tariff_price",
                "retrieve_catalog_kwh_rate",
                "get_fixed_tariff_rate",
                "lookup_sample_plan_rate",
                "read_sample_electricity_rate",
                "find_catalog_tariff_rate",
                "retrieve_sample_unit_rate",
                "get_sample_tariff_price",
            ),
            descriptions=(
                "Look up the dollar-per-kWh rate for a tariff in the fixed sample catalog.",
                "Find the rate of the specified sample electricity tariff.",
                "Retrieve the named tariff's per-kWh rate from the sample catalog.",
                "Read the fixed sample electricity rate for a tariff.",
                "Find the dollar unit rate for a sample tariff.",
                "Return the catalog rate per kWh for the given sample plan.",
                "Look up the named tariff in the fixed sample rates.",
                "Get the sample catalog's electricity price for the supplied tariff.",
                "Retrieve a sample tariff's dollar-per-kWh price.",
                "Report the specified sample tariff's unit rate.",
            ),
            parameters=(Parameter(names=("tariff", "plan")),),
        ),
        Tool(
            id="lookup_tariff_standing_charge",
            names=("lookup_tariff_standing_charge",),
            descriptions=("Find the daily standing charge for a named tariff.",),
            parameters=(Parameter(("tariff",)),),
        ),
        Tool(
            id="read_tariff_revision_date",
            names=("read_tariff_revision_date",),
            descriptions=("Find the tariff catalog's last revision date.",),
            parameters=(Parameter(("tariff",)),),
        ),
        Tool(
            id="get_tariff_payment_methods",
            names=("get_tariff_payment_methods",),
            descriptions=("List accepted payment methods for a tariff.",),
            parameters=(Parameter(("tariff",)),),
        ),
        Tool(
            id="search_tariff_service_areas",
            names=("search_tariff_service_areas",),
            descriptions=("List service areas offering the tariff.",),
            parameters=(Parameter(("tariff",)),),
        ),
    ),
    tasks=(
        Task(
            id="rate",
            traces=(
                (
                    User(
                        (
                            "What is the {tariff} rate per kWh in the sample tariff catalog?",
                            "Look up the sample electricity rate for the {tariff} tariff.",
                            "Find the per-kWh price of {tariff} in the sample tariff catalog.",
                            "In the sample electricity catalog, what rate does the {tariff} tariff have?",
                            "Retrieve the sample {tariff} tariff's dollar rate per kWh.",
                            "How much per kWh is the {tariff} plan in the sample catalog?",
                            "Give me the sample catalog electricity rate for {tariff}.",
                            "Please find the {tariff} sample tariff's per-kWh rate.",
                            "What electricity unit price is listed for {tariff} in the sample catalog?",
                            "Look up {tariff} in the sample tariff catalog and report its kWh rate.",
                            "Show the dollar-per-kWh rate for the sample {tariff} tariff.",
                            "From the sample tariff catalog, retrieve the rate for {tariff}.",
                        )
                    ),
                    Call("energy_tariff_rate_lookup"),
                    Assistant(("{result}", "Lookup result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="lookup_tariff_standing_charge",
            traces=(
                (
                    User(
                        (
                            "What fixed daily amount applies to the sample {tariff} plan even if no power is used?",
                            "On the sample {tariff} plan, what is the daily fee before any per-kWh costs?",
                        )
                    ),
                    Call("lookup_tariff_standing_charge"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="read_tariff_revision_date",
            traces=(
                (
                    User(
                        (
                            "When was the sample {tariff} entry last updated?",
                            "Give the last catalog update date for the sample {tariff} plan.",
                        )
                    ),
                    Call("read_tariff_revision_date"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_tariff_payment_methods",
            traces=(
                (
                    User(
                        (
                            "How can a customer pay a bill on the sample {tariff} plan?",
                            "Which forms of payment does the sample {tariff} plan accept?",
                        )
                    ),
                    Call("get_tariff_payment_methods"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="search_tariff_service_areas",
            traces=(
                (
                    User(
                        (
                            "Which places offer the sample {tariff} plan?",
                            "Show where customers can enroll in the {tariff} plan in the demo catalog.",
                        )
                    ),
                    Call("search_tariff_service_areas"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=cases,
        ),
    ),
)


SIMULATIONS = {
    "energy_tariff_rate_lookup": (prepare, resolve),
    "lookup_tariff_standing_charge": (direct_case, _lookup_tariff_standing_charge),
    "read_tariff_revision_date": (direct_case, _read_tariff_revision_date),
    "get_tariff_payment_methods": (direct_case, _get_tariff_payment_methods),
    "search_tariff_service_areas": (direct_case, _search_tariff_service_areas),
}
