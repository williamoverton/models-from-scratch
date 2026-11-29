from ...schema_types import (
    Decision,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    """Sample only package sizes and services that can be quoted."""
    services = ("standard", "express", "economy", "priority", "overnight")
    large_services = ("standard", "economy", "priority", "overnight")
    for _ in range(count):
        size = rng.choice(
            ("small", "medium", "large", "extra-small", "extra-large", "oversized")
        )
        yield {
            "size": size,
            "service": rng.choice(large_services if size == "large" else services),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


TRANSIT_DAYS = {
    "extra-small": {
        "economy": 5,
        "standard": 3,
        "express": 2,
        "priority": 2,
        "overnight": 1,
    },
    "small": {"economy": 6, "standard": 3, "express": 2, "priority": 2, "overnight": 1},
    "medium": {
        "economy": 6,
        "standard": 4,
        "express": 3,
        "priority": 2,
        "overnight": 1,
    },
    "large": {"economy": 7, "standard": 4, "priority": 3, "overnight": 1},
    "extra-large": {
        "economy": 8,
        "standard": 5,
        "express": 4,
        "priority": 3,
        "overnight": 1,
    },
    "oversized": {
        "economy": 9,
        "standard": 6,
        "express": 4,
        "priority": 3,
        "overnight": 1,
    },
}
PACKAGING_COST_CENTS = {
    "extra-small": {"cardboard": 85, "padded": 125},
    "small": {"cardboard": 140, "padded": 195},
    "medium": {"cardboard": 225, "padded": 330},
    "large": {"cardboard": 390, "padded": 480},
    "extra-large": {"cardboard": 560, "padded": 710},
    "oversized": {"cardboard": 825, "padded": 990},
}
WEIGHT_LIMITS = {
    "economy": 18,
    "standard": 25,
    "express": 12,
    "priority": 21,
    "overnight": 9,
}


def delivery_days(size, service):
    if size == "large" and service == "express":
        raise InvalidCombination("Express is unavailable for large packages")
    return str(TRANSIT_DAYS[size][service])


def packaging_cases(rng, count):
    for _ in range(count):
        size = rng.choice(tuple(PACKAGING_COST_CENTS))
        yield {
            "size": size,
            "packaging_type": rng.choice(tuple(PACKAGING_COST_CENTS[size])),
        }


def packaging_cost(size, packaging_type):
    cents = PACKAGING_COST_CENTS[size][packaging_type]
    return f"${cents // 100}.{cents % 100:02d}"


def weight_limit_cases(rng, count):
    for _ in range(count):
        yield {"service": rng.choice(tuple(WEIGHT_LIMITS))}


def service_weight_limit(service):
    return str(WEIGHT_LIMITS[service])


INSURANCE_TERMS = {"basic": (2, 150), "extended": (4, 300)}


def insurance_cases(rng, count):
    for i in range(count):
        value = rng.randint(25, 74) if i % 2 == 0 else rng.randint(76, 600)
        yield {
            "declared_value": str(value),
            "coverage_level": rng.choice(tuple(INSURANCE_TERMS)),
        }


def insurance_premium(declared_value, coverage_level):
    percent, minimum_cents = INSURANCE_TERMS[coverage_level]
    cents = max(minimum_cents, int(declared_value) * percent)
    return f"${cents // 100}.{cents % 100:02d}"


SCHEMA = Schema(
    id="shipping_quote",
    tools=(
        Tool(
            id="shipping_quote",
            names=(
                "shipping_quote",
                "quote_delivery",
                "calculate_sample_shipping_fee",
                "get_sample_delivery_quote",
                "lookup_shipping_fee",
                "sample_shipping_quote",
                "compute_delivery_fee",
                "quote_package_shipping",
                "get_shipping_rate",
                "calculate_package_delivery_cost",
            ),
            descriptions=(
                "Quote the fixed sample delivery fee for a package size and service; express is unavailable for large packages.",
                "Look up a sample shipping fee by size and speed, excluding large express packages.",
                "Calculate the sample package delivery fee from size and service; large express is unavailable.",
                "Return a sample shipping price for a package size and service, except large express.",
                "Find the fixed sample fee for a size and delivery service; large express is invalid.",
                "Compute the sample shipping quote for the given size and service, excluding large express.",
                "Get the sample delivery charge for a package and service; express cannot be used for large packages.",
                "Quote the sample shipping price by package size and service, with large express unavailable.",
                "Calculate the sample fee for a size and speed, rejecting large express delivery.",
                "Return the fixed sample delivery cost for a size and service other than large express.",
            ),
            parameters=(
                Parameter(names=("size", "package_size")),
                Parameter(names=("service", "speed")),
            ),
        ),
        Tool(
            id="estimate_parcel_delivery_days",
            names=("estimate_parcel_delivery_days",),
            descriptions=(
                "Return the expected transit time in days for a package size and service.",
            ),
            parameters=(Parameter(("size",)), Parameter(("service",))),
        ),
        Tool(
            id="quote_parcel_packaging_cost",
            names=("quote_parcel_packaging_cost",),
            descriptions=(
                "Quote only the cost of packing materials for the package size.",
            ),
            parameters=(Parameter(("size",)), Parameter(("packaging_type",))),
        ),
        Tool(
            id="lookup_service_weight_limit",
            names=("lookup_service_weight_limit",),
            descriptions=(
                "Return the maximum package weight allowed by a delivery service.",
            ),
            parameters=(Parameter(("service",)),),
        ),
        Tool(
            id="estimate_parcel_insurance_premium",
            names=("estimate_parcel_insurance_premium",),
            descriptions=(
                "Calculate optional insurance charges from the declared value and coverage level.",
            ),
            parameters=(Parameter(("declared_value",)), Parameter(("coverage_level",))),
        ),
    ),
    tasks=(
        Task(
            id="quote",
            traces=(
                (
                    User(
                        (
                            "What is the {service} shipping fee for a {size} package?",
                            "Quote {service} delivery for a {size} parcel.",
                            "Find the sample {service} delivery fee for a {size} package.",
                            "How much is sample shipping for a {size} parcel by {service}?",
                            "Calculate the sample {service} shipping price for package size {size}.",
                            "For a {size} package, quote the sample {service} delivery cost.",
                            "Give the sample delivery fee for {service} service and a {size} parcel.",
                            "What sample fee applies to a {size} shipment using {service}?",
                            "Look up the sample shipping quote for a {size} package sent {service}.",
                            "A parcel is {size} and the service is {service}; determine its sample shipping fee.",
                            "Quote the sample cost of {service} delivery for a package of size {size}.",
                            "Determine the sample {size} package shipping charge using {service} service.",
                        )
                    ),
                    Call("shipping_quote"),
                    Assistant(
                        (
                            "The shipping fee is {result}.",
                            "That delivery costs {result}.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="delivery_days",
            traces=(
                (
                    User(
                        (
                            "How many days is a {size} parcel expected to take with sample {service} delivery? Give the transit time, not the price.",
                            "For the sample delivery lane, tell me the expected time in transit for a {size} package sent by {service}.",
                        )
                    ),
                    Call("estimate_parcel_delivery_days"),
                    Assistant(
                        (
                            "Expected transit: {result} days.",
                            "The parcel should take {result} days.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="packaging_cost",
            traces=(
                (
                    User(
                        (
                            "How much do {packaging_type} packing materials cost for a {size} parcel in the sample supplies catalog? Exclude shipping.",
                            "Quote the materials price only for wrapping a {size} parcel with the sample {packaging_type} option.",
                        )
                    ),
                    Call("quote_parcel_packaging_cost"),
                    Assistant(
                        (
                            "Materials cost: {result}.",
                            "The packaging alone is {result}.",
                        )
                    ),
                ),
            ),
            cases=packaging_cases,
        ),
        Task(
            id="weight_limit",
            traces=(
                (
                    User(
                        (
                            "What is the parcel weight cap in kilograms for sample {service} delivery?",
                            "How heavy can a single parcel be under the sample {service} service? Give the published maximum in kilograms.",
                        )
                    ),
                    Call("lookup_service_weight_limit"),
                    Assistant(
                        (
                            "Weight limit: {result} kg.",
                            "The maximum parcel weight is {result} kg.",
                        )
                    ),
                ),
            ),
            cases=weight_limit_cases,
        ),
        Task(
            id="insurance",
            traces=(
                (
                    User(
                        (
                            "What is the optional insurance premium alone for a parcel valued at ${declared_value} on the sample {coverage_level} coverage plan?",
                            "Estimate just the insurance charge for {coverage_level} cover at a declared parcel value of ${declared_value}, excluding shipping.",
                        )
                    ),
                    Call("estimate_parcel_insurance_premium"),
                    Assistant(
                        (
                            "Estimated insurance premium: {result}.",
                            "Insurance would add {result}.",
                        )
                    ),
                ),
            ),
            cases=insurance_cases,
        ),
    ),
)


def resolve(size, service):
    if size == "large" and service == "express":
        raise InvalidCombination("Express is unavailable for large packages")
    fees = {
        "extra-small": 3,
        "small": 5,
        "medium": 8,
        "large": 12,
        "extra-large": 16,
        "oversized": 22,
    }
    surcharges = {
        "economy": 0,
        "standard": 0,
        "express": 4,
        "priority": 7,
        "overnight": 12,
    }
    return f"${fees[size] + surcharges[service]:.2f}"


SIMULATIONS = {
    "shipping_quote": (prepare, resolve),
    "estimate_parcel_delivery_days": (prepare, delivery_days),
    "quote_parcel_packaging_cost": (prepare, packaging_cost),
    "lookup_service_weight_limit": (prepare, service_weight_limit),
    "estimate_parcel_insurance_premium": (prepare, insurance_premium),
}
