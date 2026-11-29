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


def cases(rng, count):
    for _ in range(count):
        names = rng.sample(("North", "South", "East", "West", "Central", "Harbor"), 3)
        required = rng.randint(10, 100)
        stocks = [
            required + rng.randint(0, 30),
            required - rng.randint(1, 9),
            required - rng.randint(1, 9),
        ]
        rng.shuffle(stocks)
        rows = list(zip(names, stocks))
        rng.shuffle(rows)
        yield {
            "required": str(required),
            "warehouses": "; ".join(f"{name}={stock}" for name, stock in rows),
        }


def prepare(*, task_id, case):
    rows = [row.strip().split("=") for row in case["warehouses"].split(";")]
    warehouse = next(
        name for name, stock in rows if int(stock) >= int(case["required"])
    )
    return Decision(fields=case, arguments={"warehouse": warehouse})


def resolve(warehouse):
    return f"Selected warehouse {warehouse}"


DISPATCH_CUTOFFS = {
    "North": "16:30",
    "South": "15:00",
    "East": "17:15",
    "West": "14:45",
    "Central": "18:00",
    "Harbor": "16:00",
}

POSTCODE_GRID = {
    "PX1": (0, 2),
    "PX2": (3, 5),
    "PX3": (7, 2),
    "PX4": (2, 0),
    "PX5": (4, 4),
    "PX6": (9, 5),
    "PX7": (5, 1),
    "PX8": (0, 6),
}


def cases_partial_fulfillment(rng, count):
    for _ in range(count):
        required = rng.randint(5, 120)
        yield {
            "warehouse": rng.choice(tuple(DISPATCH_CUTOFFS)),
            "required_units": str(required),
            "available_units": str(rng.randrange(required)),
        }


def resolve_partial_fulfillment(warehouse, available_units, required_units):
    return f"{warehouse} is {int(required_units) - int(available_units)} units short"


def cases_combined_supply(rng, count):
    for _ in range(count):
        names = rng.sample(tuple(DISPATCH_CUTOFFS), rng.randint(2, 5))
        yield {
            "warehouse_balances": "; ".join(
                f"{name}={rng.randint(0, 100)}" for name in names
            )
        }


def resolve_combined_supply(warehouse_balances):
    return (
        f"{sum(int(row.split('=')[1]) for row in warehouse_balances.split('; '))} units"
    )


def cases_dispatch_cutoff(rng, count):
    for _ in range(count):
        yield {"warehouse": rng.choice(tuple(DISPATCH_CUTOFFS))}


def resolve_dispatch_cutoff(warehouse):
    return f"{DISPATCH_CUTOFFS[warehouse]} local time"


def cases_closest_site(rng, count):
    for _ in range(count):
        locations = rng.sample(tuple(POSTCODE_GRID), 4)
        names = rng.sample(tuple(DISPATCH_CUTOFFS), 3)
        yield {
            "destination_postcode": locations[3],
            "warehouse_postcodes": "; ".join(
                f"{name}={postcode}" for name, postcode in zip(names, locations[:3])
            ),
        }


def resolve_closest_site(warehouse_postcodes, destination_postcode):
    x, y = POSTCODE_GRID[destination_postcode]
    sites = []
    for row in warehouse_postcodes.split("; "):
        warehouse, postcode = row.split("=")
        site_x, site_y = POSTCODE_GRID[postcode]
        sites.append(((site_x - x) ** 2 + (site_y - y) ** 2, warehouse))
    return min(sites)[1]


SCHEMA = Schema(
    id="inventory_warehouse_sufficient_stock",
    tools=(
        Tool(
            id="inventory_warehouse_sufficient_stock",
            names=(
                "select_warehouse",
                "report_stock_location",
                "choose_warehouse",
                "report_warehouse",
                "select_stock_location",
                "record_warehouse_selection",
                "name_selected_warehouse",
                "set_selected_warehouse",
                "report_selected_location",
                "identify_warehouse",
            ),
            descriptions=(
                "Report the selected warehouse name.",
                "Select a warehouse by name.",
                "Record the supplied warehouse as the selection.",
                "Report the specified stock location.",
                "Select the given warehouse using its name.",
                "Return the selected warehouse's name.",
                "Identify the warehouse supplied by name.",
                "Record a selected stock location by name.",
                "Report the warehouse chosen by the caller.",
                "Set the supplied warehouse as the selected location.",
            ),
            parameters=(Parameter(names=("warehouse", "location")),),
        ),
        Tool(
            id="estimate_multiwarehouse_supply",
            names=("estimate_multiwarehouse_supply",),
            descriptions=("Add stock across warehouses to estimate combined supply.",),
            parameters=(Parameter(("warehouse_balances",)),),
        ),
        Tool(
            id="find_closest_distribution_site",
            names=("find_closest_distribution_site",),
            descriptions=("Choose the warehouse closest to a delivery postcode.",),
            parameters=(
                Parameter(("warehouse_postcodes",)),
                Parameter(("destination_postcode",)),
            ),
        ),
        Tool(
            id="quote_partial_fulfillment",
            names=("quote_partial_fulfillment",),
            descriptions=(
                "Report the units a given warehouse falls short by when it cannot fill the request.",
            ),
            parameters=(
                Parameter(("warehouse",)),
                Parameter(("available_units",)),
                Parameter(("required_units",)),
            ),
        ),
        Tool(
            id="find_warehouse_dispatch_cutoff",
            names=("find_warehouse_dispatch_cutoff",),
            descriptions=("Look up the last daily dispatch time for a warehouse.",),
            parameters=(Parameter(("warehouse",)),),
        ),
    ),
    tasks=(
        Task(
            id="sufficient",
            traces=(
                (
                    User(
                        (
                            "Select the warehouse that can supply {required} units from {warehouses}. Entries are warehouse=stock; an exact match is enough.",
                            "Which warehouse in {warehouses} has at least {required} units? Entries are warehouse=stock. Select the one that can fill the entire request.",
                            "Warehouse stocks are {warehouses}, in warehouse=stock format. Select the one able to supply all {required} units; equality is sufficient.",
                            "Find and select the warehouse with stock of at least {required} units in {warehouses}. Each entry is warehouse=stock.",
                            "From {warehouses} (warehouse=stock), select the warehouse that can fulfill the entire {required}-unit request, including an exact stock match.",
                            "A request needs {required} units. Select the warehouse with enough stock in {warehouses}; entries are warehouse=stock and exactly {required} is sufficient.",
                            "Which single warehouse can supply {required} units? Select it from {warehouses}, listed as warehouse=stock; stock equal to the request qualifies.",
                            "Given warehouse=stock entries {warehouses}, choose the warehouse holding at least {required} units for the full request.",
                            "Select a warehouse from {warehouses} to fill all {required} units. Entries are warehouse=stock; a warehouse with exactly the required quantity qualifies.",
                            "The stock list {warehouses} uses warehouse=stock. Select the warehouse whose stock meets or exceeds the full requirement of {required} units.",
                            "For a {required}-unit order, select the warehouse able to supply the whole quantity from {warehouses} (warehouse=stock); an exact match counts.",
                            "Identify and select the warehouse in {warehouses} with at least {required} units. Records are warehouse=stock and the entire request must be filled.",
                        )
                    ),
                    Call("inventory_warehouse_sufficient_stock"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="partial_fulfillment",
            traces=(
                (
                    User(
                        (
                            "We need {required_units} units and {warehouse} has {available_units}. How many units short is that warehouse?",
                            "Report how many units would remain unfilled at {warehouse}, with {available_units} available against {required_units} requested. Do not select another site.",
                        )
                    ),
                    Call("quote_partial_fulfillment"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_partial_fulfillment,
        ),
        Task(
            id="combined_supply",
            traces=(
                (
                    User(
                        (
                            "Add up units on hand across these warehouses: {warehouse_balances} (warehouse=units).",
                            "If all sites pool their stock, what quantity is available? {warehouse_balances} (warehouse=units).",
                        )
                    ),
                    Call("estimate_multiwarehouse_supply"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_combined_supply,
        ),
        Task(
            id="dispatch_cutoff",
            traces=(
                (
                    User(
                        (
                            "When is the last daily dispatch from the {warehouse} warehouse in the sample schedule?",
                            "Look up the local cutoff time for sending a shipment from {warehouse} today, using the regular dispatch schedule.",
                        )
                    ),
                    Call("find_warehouse_dispatch_cutoff"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_dispatch_cutoff,
        ),
        Task(
            id="closest_site",
            traces=(
                (
                    User(
                        (
                            "On the sample postcode map, which warehouse is nearest to {destination_postcode} by straight-line distance? {warehouse_postcodes} (warehouse=postcode). Break ties alphabetically.",
                            "Find the closest site to delivery postcode {destination_postcode} on the fictional grid. Sites: {warehouse_postcodes} (warehouse=postcode). If tied, use the first warehouse alphabetically.",
                        )
                    ),
                    Call("find_closest_distribution_site"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_closest_site,
        ),
    ),
)


SIMULATIONS = {
    "inventory_warehouse_sufficient_stock": (prepare, resolve),
    "quote_partial_fulfillment": (direct_case, resolve_partial_fulfillment),
    "estimate_multiwarehouse_supply": (direct_case, resolve_combined_supply),
    "find_warehouse_dispatch_cutoff": (direct_case, resolve_dispatch_cutoff),
    "find_closest_distribution_site": (direct_case, resolve_closest_site),
}
