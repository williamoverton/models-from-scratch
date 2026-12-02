"""Read textile labels and evaluate proposed settings in an offline catalog."""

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


# Fiber content never substitutes for a care entry on the specific article.
_ARTICLES = {
    "Alder shirt": ("100% cotton", {"wash": "tub 30", "iron": "iron two dots"}),
    "Dune wrap": (
        "70% wool, 30% silk",
        {"wash": "crossed-out tub", "iron": "iron one dot"},
    ),
    "Reed scarf": ("100% linen", {"wash": "tub 40", "iron": "iron three dots"}),
    "Brook vest": ("not recorded", {"wash": "tub 30", "iron": "crossed-out iron"}),
    "Fawn tunic": ("100% cotton", {"wash": "tub 40"}),
}

# This catalog uses an older care legend, including its ironing temperatures.
_SYMBOLS = {
    "tub 30": ("machine wash up to 30°C", 30),
    "tub 40": ("machine wash up to 40°C", 40),
    "crossed-out tub": ("do not wash", None),
    "iron one dot": ("iron up to 110°C", 110),
    "iron two dots": ("iron up to 150°C", 150),
    "iron three dots": ("iron up to 200°C", 200),
    "crossed-out iron": ("do not iron", None),
}


def _articles(rng, count):
    """Sample articles alongside settings used by both lookup and decision tasks."""
    settings = {"wash": ("20", "30", "40", "60"), "iron": ("90", "110", "150", "200")}
    for _ in range(count):
        process = rng.choice(tuple(settings))
        yield {
            "article": rng.choice(tuple(_ARTICLES)),
            "process": process,
            "temperature": rng.choice(settings[process]),
        }


def _marked_articles(rng, count):
    """Sample article/process pairs with a recorded pictogram."""
    pairs = [
        (article, process)
        for article, (_, marks) in _ARTICLES.items()
        for process in marks
    ]
    for _ in range(count):
        article, process = rng.choice(pairs)
        yield {"article": article, "process": process}


def _symbols(rng, count):
    """Sample descriptions of printed pictograms, not their meanings."""
    for _ in range(count):
        yield {"symbol": rng.choice(tuple(_SYMBOLS))}


def _fiber(article):
    """Return the composition printed on the article record."""
    return _ARTICLES[article][0]


def _symbol(symbol):
    """Decode a standalone pictogram without making an article decision."""
    return _SYMBOLS[symbol][0]


def _mark(article, process):
    """Transcribe the recorded mark without decoding it."""
    return {"symbol": _ARTICLES[article][1].get(process, "not recorded")}


def _limit(article, process):
    """Read the article's recorded limit for a process."""
    mark = _ARTICLES[article][1].get(process)
    return _SYMBOLS[mark][0] if mark else "no limit recorded on this label"


def _setting(article, process, temperature):
    """Compare the proposed setting against the article label only."""
    mark = _ARTICLES[article][1].get(process)
    if mark is None:
        return "Cannot tell from the label; no mark is recorded for that process."
    wording, maximum = _SYMBOLS[mark]
    if maximum is None:
        return f"Not allowed by the label: {wording}."
    if int(temperature) > maximum:
        return f"Above the label's {maximum}°C limit."
    return f"Within the label's {maximum}°C limit."


_ARTICLE = Parameter(("article", "item", "style"))
_PROCESS = Parameter(("process", "operation", "care_step"))

SCHEMA = Schema(
    id="textile_care_label",
    tools=(
        Tool(
            "fiber",
            ("read_fiber_label", "fetch_composition", "find_textile_contents"),
            (
                "Read labeled fiber percentages.",
                "Find the recorded textile blend.",
                "Report label composition.",
            ),
            (_ARTICLE,),
        ),
        Tool(
            "decode",
            ("decode_care_mark", "interpret_pictogram", "define_label_symbol"),
            (
                "Explain a care pictogram.",
                "Translate a described symbol.",
                "Find a mark's meaning.",
            ),
            (Parameter(("symbol", "mark", "pictogram")),),
        ),
        Tool(
            "mark",
            ("read_printed_mark", "fetch_care_pictogram", "find_label_icon"),
            (
                "Transcribe an item's mark for a process.",
                "Find the icon printed for a care step.",
                "Return the recorded symbol, not its meaning.",
            ),
            (_ARTICLE, _PROCESS),
        ),
        Tool(
            "limit",
            ("read_care_limit", "fetch_label_restriction", "find_process_boundary"),
            (
                "Read an item's labeled process limit.",
                "Retrieve a restriction without testing a setting.",
                "Report what the care label permits for a process.",
            ),
            (_ARTICLE, _PROCESS),
        ),
        Tool(
            "setting",
            (
                "check_care_setting",
                "compare_label_temperature",
                "evaluate_process_option",
            ),
            (
                "Check a proposed temperature in Celsius against the label.",
                "Assess whether a Celsius setting meets the item's care limit.",
                "Compare a proposed Celsius temperature with the article's restriction.",
            ),
            (_ARTICLE, _PROCESS, Parameter(("temperature", "degrees_c", "setting_c"))),
        ),
    ),
    tasks=(
        Task(
            "composition",
            (
                (
                    User(
                        (
                            "What fibers are listed on the {article} label?",
                            "Give me the material breakdown for the {article} so I can copy it into my notes.",
                            "Do we have a labeled blend for the {article}?",
                        )
                    ),
                    Call("fiber", article="{article}"),
                    Assistant(("Recorded composition: {result}.",)),
                ),
            ),
            _articles,
        ),
        Task(
            "decode_pictogram",
            (
                (
                    User(
                        (
                            "What does '{symbol}' mean on a clothing tag?",
                            "I copied a care icon as '{symbol}'. How should I read it?",
                            "I'm filling out a legend. What's the instruction behind '{symbol}'?",
                        )
                    ),
                    Call("decode", symbol="{symbol}"),
                    Assistant(("It means {result}.",)),
                ),
            ),
            _symbols,
        ),
        Task(
            "transcribe",
            (
                (
                    User(
                        (
                            "Which icon is printed for '{process}' on the {article}?",
                            "I need to redraw the {article} tag. Describe its '{process}' icon, not the instruction.",
                            "What picture appears next to the {article}'s '{process}' step?",
                        )
                    ),
                    Call("mark", article="{article}", process="{process}"),
                    Assistant(("Recorded mark: {result.symbol}.",)),
                ),
            ),
            _articles,
        ),
        Task(
            "read_limit",
            (
                (
                    User(
                        (
                            "For the {article}, what restriction does the tag give for '{process}'?",
                            "I'm copying the {article}'s care instructions. What does it say for '{process}'?",
                            "What's the labeled '{process}' limit on the {article}?",
                        )
                    ),
                    Call("limit", article="{article}", process="{process}"),
                    Assistant(("For '{process}': {result}.",)),
                ),
            ),
            _articles,
        ),
        Task(
            "compare_setting",
            (
                (
                    User(
                        (
                            "For the {article}, does the tag allow me to {process} it at {temperature}°C?",
                            "I'm about to {process} the {article} at {temperature}°C. Does that match the label?",
                            "Can I use {temperature}°C for the {article}'s '{process}' step according to its tag?",
                        )
                    ),
                    Call(
                        "setting",
                        article="{article}",
                        process="{process}",
                        temperature="{temperature}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            _articles,
        ),
        Task(
            "artwork_then_caption",
            (
                (
                    User(
                        (
                            "I'm redrawing the {article} tag. What's its icon for '{process}'?",
                            "For the {article}, tell me what to draw for '{process}'.",
                            "Give me the '{process}' pictogram from the {article} label.",
                        )
                    ),
                    Call(
                        "mark",
                        save_as="artwork",
                        article="{article}",
                        process="{process}",
                    ),
                    Assistant(("The icon is recorded as '{artwork.symbol}'.",)),
                    User(
                        (
                            "And what should the caption under that icon say?",
                            "Now translate that picture into a care instruction.",
                            "What's the meaning of the mark you just found?",
                        )
                    ),
                    Call("decode", symbol="{artwork.symbol}"),
                    Assistant(("Use '{result}'.",)),
                ),
            ),
            _marked_articles,
        ),
    ),
)

SIMULATIONS = {
    "fiber": (direct_case, _fiber),
    "decode": (direct_case, _symbol),
    "mark": (direct_case, _mark),
    "limit": (direct_case, _limit),
    "setting": (direct_case, _setting),
}
