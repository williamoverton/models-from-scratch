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


def cases(rng, count):
    for _ in range(count):
        piece = rng.randint(10, 40)
        kerf = rng.randint(1, 3)
        stock = rng.randint(2, 8) * (piece + kerf) + rng.randint(0, piece + kerf - 1)
        yield {"stock": str(stock), "piece": str(piece), "kerf": str(kerf)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(stock, piece, kerf):
    return str(int(stock) // (int(piece) + int(kerf)))


def cut_order_cases(rng, count):
    for _ in range(count):
        yield {
            "piece": str(rng.randint(10, 150)),
            "kerf": str(rng.randint(1, 4)),
            "piece_count": str(rng.randint(1, 10)),
        }


def stock_remaining_cases(rng, count):
    for order in cut_order_cases(rng, count):
        consumed = (int(order["piece"]) + int(order["kerf"])) * int(
            order["piece_count"]
        )
        yield {**order, "stock": str(consumed + rng.randint(0, 250))}


def cut_loss_cases(rng, count):
    for _ in range(count):
        yield {"kerf": str(rng.randint(1, 4)), "cut_count": str(rng.randint(1, 30))}


def stock_conversion_cases(rng, count):
    for _ in range(count):
        yield {"stock": str(rng.randint(20, 1200))}


def cut_order_length(piece, kerf, piece_count):
    return (int(piece) + int(kerf)) * int(piece_count)


def resolve_calculate_stock_remaining(stock, piece, kerf, piece_count):
    return f"{int(stock) - cut_order_length(piece, kerf, piece_count)} mm"


def resolve_calculate_cut_loss_total(kerf, cut_count):
    return f"{int(kerf) * int(cut_count)} mm"


def resolve_convert_stock_length_to_inches(stock):
    return f"{int(stock) / 25.4:.2f} in"


def resolve_calculate_required_stock_length(piece, kerf, piece_count):
    return f"{cut_order_length(piece, kerf, piece_count)} mm"


SCHEMA = Schema(
    id="workshop_cut_plan",
    tools=(
        Tool(
            id="workshop_cut_plan",
            names=(
                "calculate_cut_pieces",
                "plan_stock_cuts",
                "count_complete_pieces",
                "calculate_stock_yield",
                "compute_cut_count",
                "estimate_piece_count",
                "determine_cut_capacity",
                "calculate_piece_yield",
                "count_pieces_with_kerf",
                "compute_stock_pieces",
            ),
            descriptions=(
                "Calculate complete pieces with one saw cut per piece.",
                "Divide stock length by piece length plus kerf and round down.",
                "Count complete pieces from stock including kerf for every cut.",
                "Compute the maximum pieces when each piece consumes its length plus kerf.",
                "Determine how many pieces fit with one cut per piece.",
                "Calculate piece yield from stock length, piece length, and saw kerf.",
                "Find the whole-piece count including the final cut’s kerf.",
                "Return the floor of stock length divided by piece length plus kerf.",
                "Compute stock capacity for complete pieces with a cut per piece.",
                "Count pieces allowing for saw kerf on every piece.",
            ),
            parameters=(
                Parameter(names=("stock", "stock_length")),
                Parameter(names=("piece", "piece_length")),
                Parameter(names=("kerf", "saw_kerf")),
            ),
        ),
        Tool(
            id="calculate_stock_remaining",
            names=("calculate_stock_remaining",),
            descriptions=(
                "Compute the length remaining after a specified number of completed pieces and their cuts.",
            ),
            parameters=(
                Parameter(("stock",)),
                Parameter(("piece",)),
                Parameter(("kerf",)),
                Parameter(("piece_count",)),
            ),
        ),
        Tool(
            id="calculate_cut_loss_total",
            names=("calculate_cut_loss_total",),
            descriptions=(
                "Calculate the material consumed by a specified number of cuts.",
            ),
            parameters=(Parameter(("kerf",)), Parameter(("cut_count",))),
        ),
        Tool(
            id="convert_stock_length_to_inches",
            names=("convert_stock_length_to_inches",),
            descriptions=("Convert stock length from millimeters to inches.",),
            parameters=(Parameter(("stock",)),),
        ),
        Tool(
            id="calculate_required_stock_length",
            names=("calculate_required_stock_length",),
            descriptions=(
                "Calculate how much material is needed for a requested piece count.",
            ),
            parameters=(
                Parameter(("piece",)),
                Parameter(("kerf",)),
                Parameter(("piece_count",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="cut_plan",
            traces=(
                (
                    User(
                        (
                            "A {stock} mm stock is cut into {piece} mm pieces. Each piece requires one saw cut, including the last, and each cut consumes {kerf} mm of stock. What is the maximum number of complete pieces?",
                            "Plan cuts from {stock} mm stock for {piece} mm pieces. Use one cut per piece, even the final piece; each cut loses {kerf} mm as kerf. How many complete pieces fit?",
                            "With {stock} mm of stock, how many complete {piece} mm pieces fit if every piece, including the last, needs a cut consuming {kerf} mm?",
                            "Calculate whole-piece yield from {stock} mm stock and {piece} mm pieces, allowing {kerf} mm kerf for each cut, including the final cut.",
                            "Stock length is {stock} mm; each {piece} mm piece requires one {kerf} mm kerf cut, even the last. Find the maximum complete pieces.",
                            "How many complete {piece} mm lengths can be cut from {stock} mm if every piece uses one cut losing {kerf} mm, including the final piece?",
                            "Divide {stock} mm stock into {piece} mm pieces, counting a {kerf} mm saw cut per piece including the last; report the maximum whole-piece count.",
                            "Find the maximum number of complete pieces from {stock} mm stock, with {piece} mm per piece and {kerf} mm lost to each piece’s cut, including the last.",
                            "Each {piece} mm piece takes one cut of {kerf} mm kerf, even the final piece. What is the whole-piece capacity of {stock} mm stock?",
                            "For {stock} mm stock, count complete {piece} mm pieces assuming one {kerf} mm kerf cut for every piece, last included.",
                            "What is the largest whole number of {piece} mm pieces from {stock} mm stock when each requires a {kerf} mm cut, including the final piece?",
                            "Plan the yield of {stock} mm stock: pieces are {piece} mm and each, including the last, requires a saw cut consuming {kerf} mm. Give the maximum complete count.",
                        )
                    ),
                    Call("workshop_cut_plan"),
                    Assistant(("{result} pieces.", "Maximum: {result} pieces.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="calculate_stock_remaining",
            traces=(
                (
                    User(
                        (
                            "From {stock} mm of stock I cut {piece_count} pieces of {piece} mm. Each piece needs one cut, losing {kerf} mm. How much stock is left?",
                            "What stock length remains after taking {piece_count} pieces at {piece} mm each from {stock} mm, with {kerf} mm of kerf on every cut including the last?",
                        )
                    ),
                    Call("calculate_stock_remaining"),
                    Assistant(
                        (
                            "The remaining stock is {result}.",
                            "Leftover length: {result}.",
                        )
                    ),
                ),
            ),
            cases=stock_remaining_cases,
        ),
        Task(
            id="calculate_cut_loss_total",
            traces=(
                (
                    User(
                        (
                            "I make {cut_count} cuts with a kerf of {kerf} mm each. How much material is lost to kerf alone?",
                            "Find the combined cutting loss for {cut_count} cuts that each consume {kerf} mm, excluding the pieces themselves.",
                        )
                    ),
                    Call("calculate_cut_loss_total"),
                    Assistant(
                        ("The cuts consume {result}.", "Total kerf loss: {result}.")
                    ),
                ),
            ),
            cases=cut_loss_cases,
        ),
        Task(
            id="convert_stock_length_to_inches",
            traces=(
                (
                    User(
                        (
                            "Convert {stock} mm of stock to inches, rounded to two decimal places.",
                            "What is the length in inches of a {stock} mm stock piece? Round to the nearest hundredth.",
                        )
                    ),
                    Call("convert_stock_length_to_inches"),
                    Assistant(
                        (
                            "The stock is {result} long.",
                            "Equivalent stock length: {result}.",
                        )
                    ),
                ),
            ),
            cases=stock_conversion_cases,
        ),
        Task(
            id="calculate_required_stock_length",
            traces=(
                (
                    User(
                        (
                            "How long must my stock be to cut {piece_count} pieces of {piece} mm, allowing {kerf} mm for each cut including the last?",
                            "I need {piece_count} pieces, each {piece} mm long. Each piece needs one cut that removes {kerf} mm. Give the minimum starting length.",
                        )
                    ),
                    Call("calculate_required_stock_length"),
                    Assistant(
                        (
                            "The minimum stock length is {result}.",
                            "Required starting length: {result}.",
                        )
                    ),
                ),
            ),
            cases=cut_order_cases,
        ),
    ),
)


SIMULATIONS = {
    "workshop_cut_plan": (prepare, resolve),
    "calculate_stock_remaining": (prepare, resolve_calculate_stock_remaining),
    "calculate_cut_loss_total": (prepare, resolve_calculate_cut_loss_total),
    "convert_stock_length_to_inches": (prepare, resolve_convert_stock_length_to_inches),
    "calculate_required_stock_length": (
        prepare,
        resolve_calculate_required_stock_length,
    ),
}
