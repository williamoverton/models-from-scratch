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
        yield {
            "adult_count": rng.randint(1, 300),
            "adult_price": rng.randint(10, 80),
            "child_count": rng.randint(1, 150),
            "child_price": rng.randint(5, 30),
        }


def prepare(*, task_id, case):
    return Decision(
        fields=case, arguments={key: str(value) for key, value in case.items()}
    )


def resolve(adult_count, adult_price, child_count, child_price):
    revenue = int(adult_count) * int(adult_price) + int(child_count) * int(child_price)
    return f"${revenue}"


_PROCESSING_CENTS = {"online": (50, 125), "box office": (0, 40), "phone": (150, 65)}


def _quantity_cases(rng, count):
    for _ in range(count):
        yield {
            "adult_count": str(rng.randint(0, 300)),
            "child_count": str(rng.randint(0, 150)),
        }


def _price_cases(rng, count):
    for _ in range(count):
        adult = rng.randint(10, 80)
        yield {"adult_price": str(adult), "child_price": str(rng.randint(5, adult))}


def _processing_cases(rng, count):
    for _ in range(count):
        yield {
            "ticket_count": str(rng.randint(1, 20)),
            "sales_channel": rng.choice(tuple(_PROCESSING_CENTS)),
        }


def _adult_sales_cases(rng, count):
    for _ in range(count):
        yield {
            "adult_count": str(rng.randint(0, 300)),
            "adult_price": str(rng.randint(10, 80)),
        }


def _sum_ticket_quantities(adult_count, child_count):
    return f"{int(adult_count) + int(child_count)} tickets"


def _measure_child_ticket_discount(adult_price, child_price):
    return f"${int(adult_price) - int(child_price)}"


def _quote_ticket_processing_fee(ticket_count, sales_channel):
    base, per_ticket = _PROCESSING_CENTS[sales_channel]
    dollars, cents = divmod(base + per_ticket * int(ticket_count), 100)
    return f"${dollars}.{cents:02d}"


def _calculate_adult_sales_subtotal(adult_count, adult_price):
    return f"${int(adult_count) * int(adult_price)}"


SCHEMA = Schema(
    id="events_ticket_revenue",
    tools=(
        Tool(
            id="events_ticket_revenue",
            names=(
                "calculate_ticket_revenue",
                "sum_ticket_category_revenue",
                "compute_gross_ticket_sales",
                "total_adult_child_sales",
                "calculate_event_ticket_income",
                "sum_adult_child_revenue",
                "compute_ticket_sales_total",
                "find_gross_event_revenue",
                "calculate_category_ticket_sales",
                "total_ticket_revenue_before_fees",
            ),
            descriptions=(
                "Sum revenue across adult and child ticket categories.",
                "Calculate gross ticket sales before fees.",
                "Multiply each ticket count by its price and add the adult and child totals.",
                "Compute gross adult and child ticket revenue without fees.",
                "Find total ticket sales from the two category counts and prices.",
                "Add adult ticket revenue to child ticket revenue.",
                "Calculate the combined gross sales of adult and child tickets.",
                "Determine ticket income as each category's count times its price, summed.",
                "Compute total ticket revenue before fees for both categories.",
                "Sum the sales values of the adult and child tickets.",
            ),
            parameters=(
                Parameter(names=("adult_count", "adult_tickets")),
                Parameter(names=("adult_price", "adult_ticket_price")),
                Parameter(names=("child_count", "child_tickets")),
                Parameter(names=("child_price", "child_ticket_price")),
            ),
        ),
        Tool(
            id="sum_ticket_quantities",
            names=("sum_ticket_quantities",),
            descriptions=("Add the adult and child ticket headcounts.",),
            parameters=(
                Parameter(("adult_count",)),
                Parameter(("child_count",)),
            ),
        ),
        Tool(
            id="measure_child_ticket_discount",
            names=("measure_child_ticket_discount",),
            descriptions=("Find the difference between adult and child prices.",),
            parameters=(
                Parameter(("adult_price",)),
                Parameter(("child_price",)),
            ),
        ),
        Tool(
            id="quote_ticket_processing_fee",
            names=("quote_ticket_processing_fee",),
            descriptions=("Quote the processing fee for one order.",),
            parameters=(
                Parameter(("ticket_count",)),
                Parameter(("sales_channel",)),
            ),
        ),
        Tool(
            id="calculate_adult_sales_subtotal",
            names=("calculate_adult_sales_subtotal",),
            descriptions=("Total sales for the adult ticket category only.",),
            parameters=(
                Parameter(("adult_count",)),
                Parameter(("adult_price",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="revenue",
            traces=(
                (
                    User(
                        (
                            "An event sold {adult_count} adult tickets at ${adult_price} each and {child_count} child tickets at ${child_price} each. Calculate total gross ticket revenue before fees.",
                            "Add ticket revenue for {adult_count} adult tickets at ${adult_price} each and {child_count} child tickets at ${child_price} each.",
                            "Find gross revenue before fees from {adult_count} adult tickets at ${adult_price} each and {child_count} child tickets at ${child_price} each.",
                            "An event sold {adult_count} adult tickets for ${adult_price} apiece plus {child_count} child tickets for ${child_price} apiece. What are gross ticket sales before fees?",
                            "Calculate total ticket income before fees: adults {adult_count} at ${adult_price}, children {child_count} at ${child_price}.",
                            "What is the combined gross revenue before fees for {adult_count} adult tickets priced ${adult_price} each and {child_count} child tickets priced ${child_price} each?",
                            "Multiply {adult_count} adult tickets by ${adult_price} and {child_count} child tickets by ${child_price}, then sum for gross revenue before fees.",
                            "Ticket sales were {adult_count} adults at ${adult_price} each and {child_count} children at ${child_price} each. Find the total before fees.",
                            "Compute gross event ticket revenue before fees given {adult_count} adult tickets at ${adult_price} and {child_count} child tickets at ${child_price} each.",
                            "How much gross revenue before fees comes from {adult_count} adult tickets at ${adult_price} each and {child_count} child tickets at ${child_price} each?",
                            "Add adult sales of {adult_count} tickets at ${adult_price} each to child sales of {child_count} tickets at ${child_price} each; report the gross before fees.",
                            "For {adult_count} adult tickets costing ${adult_price} each and {child_count} child tickets costing ${child_price} each, calculate total sales before fees.",
                        )
                    ),
                    Call("events_ticket_revenue"),
                    Assistant(("Revenue: {result}.", "Gross revenue: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="sum_ticket_quantities",
            traces=(
                (
                    User(
                        (
                            "We sold {adult_count} adult tickets and {child_count} child tickets. How many tickets did we sell in all?",
                            "Combine the {adult_count} adults’ and {child_count} children’s admissions into one ticket count.",
                        )
                    ),
                    Call("sum_ticket_quantities"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_quantity_cases,
        ),
        Task(
            id="measure_child_ticket_discount",
            traces=(
                (
                    User(
                        (
                            "Adults pay ${adult_price} and children pay ${child_price}. What is the dollar discount per child ticket?",
                            "How much less is a ${child_price} child admission than a ${adult_price} adult admission?",
                        )
                    ),
                    Call("measure_child_ticket_discount"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_price_cases,
        ),
        Task(
            id="quote_ticket_processing_fee",
            traces=(
                (
                    User(
                        (
                            "In the sample fee schedule, what processing charge applies to an order of {ticket_count} tickets through the {sales_channel} channel?",
                            "Quote only the sample handling cost for {ticket_count} tickets purchased via {sales_channel}.",
                        )
                    ),
                    Call("quote_ticket_processing_fee"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_processing_cases,
        ),
        Task(
            id="calculate_adult_sales_subtotal",
            traces=(
                (
                    User(
                        (
                            "What were gross sales from {adult_count} adult tickets at ${adult_price} each, excluding all other categories?",
                            "Report just the adult box-office intake before fees: {adult_count} admissions at ${adult_price} apiece.",
                        )
                    ),
                    Call("calculate_adult_sales_subtotal"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_adult_sales_cases,
        ),
    ),
)


SIMULATIONS = {
    "events_ticket_revenue": (prepare, resolve),
    "sum_ticket_quantities": (direct_case, _sum_ticket_quantities),
    "measure_child_ticket_discount": (direct_case, _measure_child_ticket_discount),
    "quote_ticket_processing_fee": (direct_case, _quote_ticket_processing_fee),
    "calculate_adult_sales_subtotal": (direct_case, _calculate_adult_sales_subtotal),
}
