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
        total = rng.choice((4, 5, 10, 20, 25, 50, 100))
        yield {"surveyed": rng.randint(0, total), "total": total}


def prepare(*, task_id, case):
    return Decision(
        fields=case, arguments={key: str(value) for key, value in case.items()}
    )


def resolve(surveyed, total):
    return f"{int(surveyed) * 100 // int(total)}%"


def resolve_unsurveyed(surveyed, total):
    return f"{int(total) - int(surveyed)} ha"


def speed_cases(rng, count):
    for _ in range(count):
        hours = rng.randint(1, 16)
        yield {
            "surveyed_hectares": str(hours * rng.randint(1, 20)),
            "crew_hours": str(hours),
        }


def resolve_speed(surveyed_hectares, crew_hours):
    return f"{int(surveyed_hectares) / int(crew_hours):g} ha per crew-hour"


def transect_cases(rng, count):
    for _ in range(count):
        planned = rng.choice((5, 10, 20, 25, 50, 100))
        yield {
            "completed_transects": str(rng.randint(0, planned)),
            "planned_transects": str(planned),
        }


def resolve_transects(completed_transects, planned_transects):
    return f"{int(completed_transects) * 100 / int(planned_transects):g}%"


def budget_cases(rng, count):
    for _ in range(count):
        yield {
            "plot_count": str(rng.randint(2, 40)),
            "cost_per_plot": str(rng.randint(15, 120)),
        }


def resolve_budget(plot_count, cost_per_plot):
    return f"${int(plot_count) * int(cost_per_plot)}"


SCHEMA = Schema(
    id="conservation_survey_coverage",
    tools=(
        Tool(
            id="conservation_survey_coverage",
            names=(
                "calculate_survey_coverage",
                "survey_coverage_percent",
                "compute_surveyed_site_percentage",
                "find_survey_area_coverage",
                "calculate_site_survey_percent",
                "derive_survey_coverage",
                "compute_surveyed_area_percent",
                "determine_site_coverage_percent",
                "find_surveyed_percentage",
                "calculate_coverage_from_areas",
            ),
            descriptions=(
                "Calculate surveyed area as a percentage of site area.",
                "Compute survey area coverage percentage.",
                "Divide surveyed area by total site area and express the result as a percentage.",
                "Find what percentage of the site area has been surveyed.",
                "Compute surveyed area times 100 divided by total area using integer division.",
                "Determine the surveyed proportion of the site as a whole-number percentage.",
                "Calculate percentage coverage from surveyed and total site areas.",
                "Return the surveyed share of the total area as a percentage.",
                "Compute site survey coverage using surveyed hectares and total hectares.",
                "Find the whole-number percentage of site area surveyed.",
            ),
            parameters=(
                Parameter(names=("surveyed", "surveyed_area")),
                Parameter(names=("total", "site_area")),
            ),
        ),
        Tool(
            id="calculate_unsurveyed_hectares",
            names=("calculate_unsurveyed_hectares",),
            descriptions=(
                "Subtract surveyed hectares from the site area and return hectares.",
            ),
            parameters=(
                Parameter(("surveyed",)),
                Parameter(("total",)),
            ),
        ),
        Tool(
            id="estimate_survey_crew_speed",
            names=("estimate_survey_crew_speed",),
            descriptions=("Calculate hectares covered per crew-hour.",),
            parameters=(
                Parameter(("surveyed_hectares",)),
                Parameter(("crew_hours",)),
            ),
        ),
        Tool(
            id="calculate_transect_completion",
            names=("calculate_transect_completion",),
            descriptions=(
                "Return the percentage of planned transects completed by count.",
            ),
            parameters=(
                Parameter(("completed_transects",)),
                Parameter(("planned_transects",)),
            ),
        ),
        Tool(
            id="estimate_survey_plot_budget",
            names=("estimate_survey_plot_budget",),
            descriptions=("Price survey work by plot count and cost per plot.",),
            parameters=(
                Parameter(("plot_count",)),
                Parameter(("cost_per_plot",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="coverage",
            traces=(
                (
                    User(
                        (
                            "A site covers {total} hectares, of which {surveyed} hectares were surveyed. Calculate surveyed area divided by site area as a percentage.",
                            "What percentage of a {total}-hectare site was surveyed if {surveyed} hectares were covered?",
                            "Of {total} hectares in the site, {surveyed} hectares have been surveyed. Express that coverage as a percentage.",
                            "Divide the surveyed {surveyed} hectares by the total {total} hectares and calculate the percentage covered.",
                            "How much of the site, in percent, has been surveyed? Its total area is {total} hectares and the survey covered {surveyed} hectares.",
                            "A survey covered {surveyed} hectares within a {total}-hectare site. Determine the surveyed share as a percentage.",
                            "Compute survey coverage in percent for {surveyed} hectares surveyed out of {total} hectares overall.",
                            "The surveyed footprint is {surveyed} hectares; the entire site measures {total} hectares. Find the percentage surveyed.",
                            "For a site of {total} hectares, turn the {surveyed} hectares surveyed into a percentage of the total area.",
                            "Calculate the ratio of {surveyed} surveyed hectares to {total} site hectares as a percentage.",
                            "A conservation team surveyed {surveyed} hectares of a {total}-hectare site. What is its percentage coverage?",
                            "Express the surveyed fraction as a percentage: {surveyed} hectares covered, {total} hectares in the site.",
                        )
                    ),
                    Call("conservation_survey_coverage"),
                    Assistant(("Coverage: {result}.", "{result} of the site.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="unsurveyed",
            traces=(
                (
                    User(
                        (
                            "We surveyed {surveyed} of {total} hectares. What area still needs surveying?",
                            "The site is {total} ha and work is done on {surveyed} ha. Give the uncovered area in hectares.",
                        )
                    ),
                    Call("calculate_unsurveyed_hectares"),
                    Assistant(("{result} remain to be surveyed.",)),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="speed",
            traces=(
                (
                    User(
                        (
                            "The crew covered {surveyed_hectares} hectares in {crew_hours} crew-hours. How much ground did it cover per crew-hour?",
                            "Divide the {surveyed_hectares} hectares surveyed by the {crew_hours} crew-hours logged. What was the average pace?",
                        )
                    ),
                    Call("estimate_survey_crew_speed"),
                    Assistant(("Average pace: {result}.",)),
                ),
            ),
            cases=speed_cases,
        ),
        Task(
            id="transects",
            traces=(
                (
                    User(
                        (
                            "We finished {completed_transects} of {planned_transects} planned transects. What percent are done by count?",
                            "The field team planned {planned_transects} transects and walked {completed_transects}. Report percent complete, not area coverage.",
                        )
                    ),
                    Call("calculate_transect_completion"),
                    Assistant(("Transects completed: {result}.",)),
                ),
            ),
            cases=transect_cases,
        ),
        Task(
            id="plot_budget",
            traces=(
                (
                    User(
                        (
                            "At ${cost_per_plot} per plot, what should we budget to survey {plot_count} plots?",
                            "The contract covers {plot_count} plots at a flat ${cost_per_plot} each. What is the total price?",
                        )
                    ),
                    Call("estimate_survey_plot_budget"),
                    Assistant(("Budget: {result}.",)),
                ),
            ),
            cases=budget_cases,
        ),
    ),
)


SIMULATIONS = {
    "conservation_survey_coverage": (prepare, resolve),
    "calculate_unsurveyed_hectares": (prepare, resolve_unsurveyed),
    "estimate_survey_crew_speed": (direct_case, resolve_speed),
    "calculate_transect_completion": (direct_case, resolve_transects),
    "estimate_survey_plot_budget": (direct_case, resolve_budget),
}
